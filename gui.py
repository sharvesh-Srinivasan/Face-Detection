import tkinter as tk
from tkinter import ttk, messagebox, font
from face_recognition import FaceRecognition
from utils import generate_embeddings_for_user, save_student, assure_path_exists, check_student_exists, get_all_students, check_face_exists_in_database, capture_face_sample_for_verification
import cv2
import os
import pyttsx3
import threading
from datetime import datetime

TRAINING_DIR = "TrainingImage"

# Initialize text-to-speech
try:
    tts_engine = pyttsx3.init()
    tts_engine.setProperty('rate', 150)
    tts_engine.setProperty('volume', 0.8)
    tts_enabled = True
    print("🔊 GUI Text-to-speech initialized")
except Exception as e:
    print(f"⚠️ Could not initialize GUI text-to-speech: {e}")
    tts_enabled = False

def speak_gui(text):
    """Text-to-speech for GUI messages"""
    if tts_enabled:
        try:
            def tts_worker():
                try:
                    import time
                    time.sleep(0.1)  # Prevent conflicts
                    
                    # Create fresh engine
                    temp_engine = pyttsx3.init()
                    temp_engine.setProperty('rate', 150)
                    temp_engine.setProperty('volume', 0.8)
                    temp_engine.say(text)
                    temp_engine.runAndWait()
                    
                    # Cleanup
                    del temp_engine
                except Exception as e:
                    pass  # Silently handle
            threading.Thread(target=tts_worker, daemon=True).start()
        except Exception as e:
            pass  # Silently handle

# Modern color scheme
COLORS = {
    'primary': '#2E3440',      # Dark blue-gray
    'secondary': '#3B4252',    # Slightly lighter
    'accent': '#5E81AC',       # Blue accent
    'success': '#A3BE8C',      # Green
    'warning': '#EBCB8B',      # Yellow
    'danger': '#BF616A',       # Red
    'light': '#ECEFF4',        # Light gray
    'white': '#FFFFFF',
    'text': '#2E3440',
    'text_light': '#4C566A'
}

def show_progress_dialog(title, message):
    """Show a modern progress dialog"""
    progress_window = tk.Toplevel()
    progress_window.title(title)
    progress_window.geometry('400x150')
    progress_window.configure(bg=COLORS['light'])
    progress_window.resizable(False, False)
    
    # Center the window
    progress_window.transient()
    progress_window.grab_set()
    
    tk.Label(progress_window, text=message, bg=COLORS['light'], 
             fg=COLORS['text'], font=('Segoe UI', 11)).pack(pady=30)
    
    progress_bar = ttk.Progressbar(progress_window, mode='indeterminate', length=300)
    progress_bar.pack(pady=10)
    progress_bar.start()
    
    return progress_window, progress_bar

def create_modern_button(parent, text, command, bg_color, hover_color=None, **kwargs):
    """Create a modern styled button with hover effects"""
    button = tk.Button(parent, text=text, command=command, 
                      bg=bg_color, fg=COLORS['white'],
                      font=('Segoe UI', 10, 'bold'),
                      border=0, relief='flat',
                      padx=20, pady=10,
                      cursor='hand2',
                      **kwargs)
    
    if hover_color:
        def on_enter(e):
            button.config(bg=hover_color)
        def on_leave(e):
            button.config(bg=bg_color)
        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)
    
    return button

def take_images(Id, name, progress_callback=None):
    """Enhanced image capture with progress feedback"""
    if not Id or not name:
        messagebox.showerror("Error", "Please enter both ID and Name!")
        speak_gui("Please enter both ID and Name")
        return

    if not Id.isalnum() or len(Id) < 1:
        messagebox.showerror("Error", "ID should contain only letters and numbers!")
        speak_gui("Invalid ID format")
        return
    
    if len(name.strip()) < 2:
        messagebox.showerror("Error", "Name should be at least 2 characters long!")
        speak_gui("Name too short")
        return

    # Show progress dialog
    progress_window, progress_bar = show_progress_dialog("Capturing Images", 
                                                        f"Preparing to capture images for {name}...")
    
    try:
        save_student(Id, name)  # Save student info first

        save_dir = os.path.join(TRAINING_DIR, f"{name}_{Id}")
        assure_path_exists(save_dir)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise Exception("Could not open camera")
            
        count = 0
        max_images = 30

        # Update progress message
        progress_window.children['!label'].config(text=f"Capturing images... Press ESC to stop early")
        
        while count < max_images:
            ret, frame = cap.read()
            if not ret:
                continue
                
            # Add overlay text to camera feed
            cv2.putText(frame, f"Image {count+1}/{max_images}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press ESC to stop", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                       
            cv2.imshow("Capturing Images - Look at the camera", frame)
            
            img_path = os.path.join(save_dir, f"{name}_{Id}_{count+1}.jpg")
            cv2.imwrite(img_path, frame)
            count += 1
            
            if cv2.waitKey(100) == 27:  # ESC key
                break

        cap.release()
        cv2.destroyAllWindows()
        
        # Update progress for embeddings
        progress_window.children['!label'].config(text="Generating face embeddings...")

        try:
            generate_embeddings_for_user(name, Id)
            success_msg = f"✅ Successfully captured {count} images and generated embeddings for {name}!"
        except Exception as e:
            success_msg = f"⚠️ Images captured but embeddings failed: {e}"
            
    except Exception as e:
        messagebox.showerror("Error", f"Failed to capture images: {e}")
        return
    finally:
        progress_window.destroy()

    messagebox.showinfo("Success", success_msg)
    speak_gui(f"Registration successful for {name}")

# ------------------- Modern GUI Setup -------------------
window = tk.Tk()
window.title("Face Recognition Attendance System")
window.geometry('1200x750')
window.configure(background=COLORS['light'])
window.resizable(True, True)

# Configure modern fonts
title_font = font.Font(family='Segoe UI', size=28, weight='bold')
header_font = font.Font(family='Segoe UI', size=16, weight='bold')
body_font = font.Font(family='Segoe UI', size=11)
button_font = font.Font(family='Segoe UI', size=10, weight='bold')

# Main title with modern styling
title_frame = tk.Frame(window, bg=COLORS['primary'], height=80)
title_frame.pack(fill='x', padx=0, pady=0)
title_frame.pack_propagate(False)

title = tk.Label(title_frame, text="🎯 Face Recognition Attendance System", 
                bg=COLORS['primary'], fg=COLORS['white'], font=title_font)
title.pack(pady=25)

# Status bar
status_frame = tk.Frame(window, bg=COLORS['secondary'], height=30)
status_frame.pack(fill='x', side='bottom')
status_frame.pack_propagate(False)

status_label = tk.Label(status_frame, text=f"📅 Today: {datetime.now().strftime('%B %d, %Y')} | System Ready", 
                       bg=COLORS['secondary'], fg=COLORS['light'], font=('Segoe UI', 9))
status_label.pack(side='left', padx=10, pady=5)

# Main content area
main_frame = tk.Frame(window, bg=COLORS['light'])
main_frame.pack(fill='both', expand=True, padx=20, pady=10)

# ---------------- Modern Left Panel (Attendance Monitoring) ----------------
left_panel = tk.Frame(main_frame, bg=COLORS['white'], relief='solid', bd=1)
left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))

# Left panel header
left_header = tk.Frame(left_panel, bg=COLORS['accent'], height=50)
left_header.pack(fill='x')
left_header.pack_propagate(False)

tk.Label(left_header, text="📊 Live Attendance Monitor", 
         bg=COLORS['accent'], fg=COLORS['white'], font=header_font).pack(pady=12)

# Attendance log with modern styling
log_frame = tk.Frame(left_panel, bg=COLORS['white'])
log_frame.pack(fill='both', expand=True, padx=15, pady=10)

tk.Label(log_frame, text="Recent Attendance Records", 
         bg=COLORS['white'], fg=COLORS['text'], font=('Segoe UI', 12, 'bold')).pack(anchor='w', pady=(0, 5))

# Modern treeview
style = ttk.Style()
style.theme_use('clam')
style.configure('Custom.Treeview', background=COLORS['light'], 
                foreground=COLORS['text'], fieldbackground=COLORS['light'])
style.configure('Custom.Treeview.Heading', background=COLORS['accent'], 
                foreground=COLORS['white'], font=('Segoe UI', 10, 'bold'))

columns = ('name', 'date', 'time')
tv = ttk.Treeview(log_frame, columns=columns, show='headings', height=8, style='Custom.Treeview')
for col in columns:
    tv.heading(col, text=col.upper())
    tv.column(col, width=120, anchor='center')

# Scrollbar for treeview
scrollbar = ttk.Scrollbar(log_frame, orient='vertical', command=tv.yview)
tv.configure(yscrollcommand=scrollbar.set)

tv.pack(side='left', fill='both', expand=True)
scrollbar.pack(side='right', fill='y')

# Camera feed area with modern border
camera_container = tk.Frame(log_frame, bg=COLORS['white'])
camera_container.pack(fill='x', pady=15)

tk.Label(camera_container, text="📹 Live Camera Feed", 
         bg=COLORS['white'], fg=COLORS['text'], font=('Segoe UI', 12, 'bold')).pack(anchor='w')

camera_frame = tk.Frame(camera_container, bg=COLORS['primary'], relief='solid', bd=2)
camera_frame.pack(fill='x', pady=5)
camera_frame.configure(height=200)
camera_frame.pack_propagate(False)

video_label = tk.Label(camera_frame, bg=COLORS['primary'], fg=COLORS['white'], 
                      text="Camera feed will appear here", font=body_font)
video_label.pack(fill='both', expand=True)

# Control buttons with modern styling
controls_frame = tk.Frame(log_frame, bg=COLORS['white'])
controls_frame.pack(fill='x', pady=10)

face_recog = FaceRecognition(tv, video_label)

start_btn = create_modern_button(controls_frame, "🚀 Start Attendance", 
                                face_recog.start, COLORS['success'], '#8FB376')
start_btn.pack(side='left', padx=(0, 10), fill='x', expand=True)

stop_btn = create_modern_button(controls_frame, "⏹️ Stop Attendance", 
                               face_recog.stop, COLORS['danger'], '#A85A63')
stop_btn.pack(side='left', padx=(0, 10), fill='x', expand=True)

quit_btn = create_modern_button(controls_frame, "❌ Exit Application", 
                               window.quit, COLORS['text'], COLORS['text_light'])
quit_btn.pack(side='left', fill='x', expand=True)

# ---------------- Modern Right Panel (Student Registration) ----------------
right_panel = tk.Frame(main_frame, bg=COLORS['white'], relief='solid', bd=1)
right_panel.pack(side='right', fill='both', expand=True)

# Right panel header
right_header = tk.Frame(right_panel, bg=COLORS['warning'], height=50)
right_header.pack(fill='x')
right_header.pack_propagate(False)

tk.Label(right_header, text="👤 Student Registration", 
         bg=COLORS['warning'], fg=COLORS['text'], font=header_font).pack(pady=12)

# Registration form with scrollbar
canvas_frame = tk.Frame(right_panel, bg=COLORS['white'])
canvas_frame.pack(fill='both', expand=True, padx=0, pady=0)

form_canvas = tk.Canvas(canvas_frame, bg=COLORS['white'], highlightthickness=0)
scrollbar_right = ttk.Scrollbar(canvas_frame, orient="vertical", command=form_canvas.yview)
scrollable_frame = tk.Frame(form_canvas, bg=COLORS['white'])

scrollable_frame.bind(
    "<Configure>",
    lambda e: form_canvas.configure(scrollregion=form_canvas.bbox("all"))
)

form_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
form_canvas.configure(yscrollcommand=scrollbar_right.set)

form_canvas.pack(side="left", fill="both", expand=True)
scrollbar_right.pack(side="right", fill="y")

# Enable mouse wheel scrolling
def _on_mousewheel(event):
    form_canvas.yview_scroll(int(-1*(event.delta/120)), "units")

form_canvas.bind_all("<MouseWheel>", _on_mousewheel)

form_frame = scrollable_frame

# Instructions
instructions = tk.Label(form_frame, 
                       text="Register a new student by entering their details below.\nThe system will capture 30 photos for training.",
                       bg=COLORS['white'], fg=COLORS['text_light'], 
                       font=('Segoe UI', 10), justify='left')
instructions.pack(anchor='w', pady=(20, 20), padx=(20, 20))

# Student ID field
tk.Label(form_frame, text="🆔 Student ID", bg=COLORS['white'], fg=COLORS['text'], 
         font=('Segoe UI', 12, 'bold')).pack(anchor='w', pady=(5, 5))

id_frame = tk.Frame(form_frame, bg=COLORS['white'])
id_frame.pack(fill='x', pady=(0, 10))

id_entry = tk.Entry(id_frame, font=('Segoe UI', 12), relief='solid', bd=1, 
                   bg=COLORS['light'], fg=COLORS['text'])
id_entry.pack(fill='x', ipady=8)

# Student Name field
tk.Label(form_frame, text="👤 Student Name", bg=COLORS['white'], fg=COLORS['text'], 
         font=('Segoe UI', 12, 'bold')).pack(anchor='w', pady=(5, 5))

name_frame = tk.Frame(form_frame, bg=COLORS['white'])
name_frame.pack(fill='x', pady=(0, 10))

name_entry = tk.Entry(name_frame, font=('Segoe UI', 12), relief='solid', bd=1,
                     bg=COLORS['light'], fg=COLORS['text'])
name_entry.pack(fill='x', ipady=8)

# Action buttons
button_frame = tk.Frame(form_frame, bg=COLORS['white'])
button_frame.pack(fill='x', pady=15)

def clear_form():
    """Clear registration form"""
    try:
        id_entry.delete(0, tk.END)
        name_entry.delete(0, tk.END)
        status_label.config(text=f"📅 Today: {datetime.now().strftime('%B %d, %Y')} | Form cleared")
        speak_gui("Form cleared")
    except Exception as e:
        print(f"Error clearing form: {e}")

def handle_registration():
    student_id = id_entry.get().strip()
    student_name = name_entry.get().strip()
    
    if not student_id or not student_name:
        messagebox.showwarning("Incomplete Information", "Please fill in both Student ID and Name")
        return
    
    # Validate input format
    if not student_id.isalnum() or len(student_id) < 1:
        messagebox.showerror("Invalid ID", "Student ID should contain only letters and numbers!")
        return
    
    if len(student_name) < 2:
        messagebox.showerror("Invalid Name", "Student name should be at least 2 characters long!")
        return
    
    # Check if student already exists by ID
    exists, message = check_student_exists(student_id=student_id)
    if exists:
        messagebox.showerror("Student Already Exists", 
                           f"❌ {message}\n\nPlease use a different Student ID or update the existing record.")
        return
    
    # Check if student already exists by name
    exists, message = check_student_exists(student_name=student_name)
    if exists:
        # Ask user if they want to continue with same name but different ID
        result = messagebox.askyesno("Student Name Already Exists", 
                                   f"⚠️ {message}\n\nDo you want to register this person with a different ID?\n\n" +
                                   "Click 'Yes' to continue with registration.\n" +
                                   "Click 'No' to change the name.")
        if not result:
            return
    
    # Face verification step
    try:
        # Update status
        status_label.config(text=f"📷 Capturing face for verification...")
        window.update()
        
        # Capture face sample for verification
        verification_image_path = capture_face_sample_for_verification(student_name, student_id)
        
        # Check if face already exists in database
        face_exists, matched_student, similarity_score = check_face_exists_in_database(verification_image_path)
        
        # Clean up temporary file
        try:
            os.remove(verification_image_path)
        except:
            pass
        
        if face_exists:
            # Extract name from matched student
            if matched_student:
                # matched_student format is "Name_ID"
                matched_parts = matched_student.split('_')
                if len(matched_parts) >= 2:
                    matched_name = matched_parts[0]
                    matched_id = matched_parts[1]
                else:
                    matched_name = matched_student
                    matched_id = "Unknown"
            else:
                matched_name = "Unknown"
                matched_id = "Unknown"
            
            # Show error message
            messagebox.showerror("Face Already Exists", 
                               f"🚫 This face already exists in the database!\n\n" +
                               f"📋 Matched Student: {matched_name} (ID: {matched_id})\n" +
                               f"🎯 Similarity Score: {similarity_score:.2%}\n\n" +
                               f"This person is already registered. Please verify the details or " +
                               f"use a different person for registration.")
            
            speak_gui(f"Face already exists for {matched_name}")
            status_label.config(text=f"📅 Today: {datetime.now().strftime('%B %d, %Y')} | Face verification failed")
            return
        
        # Face verification passed - proceed with registration
        status_label.config(text=f"✅ Face verification passed! Capturing training images...")
        window.update()
        
    except Exception as e:
        messagebox.showerror("Face Verification Error", 
                           f"❌ Could not verify face: {e}\n\n" +
                           f"Please ensure:\n" +
                           f"• Camera is connected and working\n" +
                           f"• Your face is clearly visible\n" +
                           f"• Good lighting conditions")
        status_label.config(text=f"📅 Today: {datetime.now().strftime('%B %d, %Y')} | Face verification failed")
        return
    
    # Update status for photo capture
    status_label.config(text=f"📸 Capturing training images for {student_name}...")
    window.update()
    
    take_images(student_id, student_name)
    clear_form()
    status_label.config(text=f"📅 Today: {datetime.now().strftime('%B %d, %Y')} | Registration complete")

capture_btn = create_modern_button(button_frame, "📸 Capture Photos & Register", 
                                  handle_registration, COLORS['accent'], '#4A6FA5')
capture_btn.pack(fill='x', pady=(0, 10))

clear_btn = create_modern_button(button_frame, "🗑️ Clear Form", 
                                clear_form, COLORS['text_light'], COLORS['text'])
clear_btn.pack(fill='x', pady=(0, 10))

def view_existing_students():
    """Show list of all registered students with edit/delete options"""
    students = get_all_students()
    
    if not students:
        messagebox.showinfo("No Students", "No students are registered in the database yet.")
        speak_gui("No students found")
        return
    
    # Create a new window to show students
    students_window = tk.Toplevel(window)
    students_window.title("Registered Students - Manage")
    students_window.geometry('600x550')
    students_window.configure(bg=COLORS['light'])
    students_window.resizable(True, True)
    
    # Center the window
    students_window.transient(window)
    students_window.grab_set()
    
    # Header
    header_frame = tk.Frame(students_window, bg=COLORS['accent'], height=50)
    header_frame.pack(fill='x')
    header_frame.pack_propagate(False)
    
    tk.Label(header_frame, text=f"👥 Registered Students ({len(students)} total)", 
             bg=COLORS['accent'], fg=COLORS['white'], 
             font=('Segoe UI', 14, 'bold')).pack(pady=12)
    
    # Students list
    list_frame = tk.Frame(students_window, bg=COLORS['white'])
    list_frame.pack(fill='both', expand=True, padx=10, pady=10)
    
    # Treeview for students
    columns = ('ID', 'Name')
    students_tree = ttk.Treeview(list_frame, columns=columns, show='headings', height=12)
    
    for col in columns:
        students_tree.heading(col, text=col)
        students_tree.column(col, width=250, anchor='center')
    
    # Add students to treeview
    for student in students:
        students_tree.insert("", "end", values=(student['id'], student['name']))
    
    # Scrollbar
    scrollbar = ttk.Scrollbar(list_frame, orient='vertical', command=students_tree.yview)
    students_tree.configure(yscrollcommand=scrollbar.set)
    
    students_tree.pack(side='left', fill='both', expand=True)
    scrollbar.pack(side='right', fill='y')
    
    # Action buttons frame
    action_frame = tk.Frame(students_window, bg=COLORS['light'])
    action_frame.pack(fill='x', padx=10, pady=10)
    
    def edit_student():
        """Edit selected student's name"""
        selected = students_tree.selection()
        if not selected:
            messagebox.showwarning("No Selection", "Please select a student to edit!")
            speak_gui("Please select a student")
            return
        
        # Get selected student data
        item = students_tree.item(selected[0])
        student_id = item['values'][0]
        old_name = item['values'][1]
        
        # Create edit dialog
        edit_window = tk.Toplevel(students_window)
        edit_window.title("Edit Student")
        edit_window.geometry('400x200')
        edit_window.configure(bg=COLORS['light'])
        edit_window.transient(students_window)
        edit_window.grab_set()
        
        tk.Label(edit_window, text=f"Edit Student: {student_id}", 
                bg=COLORS['light'], fg=COLORS['text'],
                font=('Segoe UI', 14, 'bold')).pack(pady=20)
        
        tk.Label(edit_window, text="New Name:", bg=COLORS['light'], 
                fg=COLORS['text'], font=('Segoe UI', 11)).pack(pady=5)
        
        name_var = tk.StringVar(value=old_name)
        name_edit = tk.Entry(edit_window, textvariable=name_var, 
                            font=('Segoe UI', 12), width=30)
        name_edit.pack(pady=10)
        name_edit.focus()
        
        def save_edit():
            new_name = name_var.get().strip()
            if not new_name or len(new_name) < 2:
                messagebox.showerror("Invalid Name", "Name must be at least 2 characters!")
                return
            
            try:
                # Update student in CSV
                from utils import save_student
                save_student(student_id, new_name, update_mode=True)
                
                # Update treeview
                students_tree.item(selected[0], values=(student_id, new_name))
                
                messagebox.showinfo("Success", f"Student '{student_id}' updated to '{new_name}'")
                speak_gui(f"Student {new_name} updated successfully")
                edit_window.destroy()
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to update student: {e}")
                speak_gui("Error updating student")
        
        btn_frame = tk.Frame(edit_window, bg=COLORS['light'])
        btn_frame.pack(pady=20)
        
        save_btn = create_modern_button(btn_frame, "✅ Save", save_edit, 
                                       COLORS['success'], '#8FB376')
        save_btn.pack(side='left', padx=5)
        
        cancel_btn = create_modern_button(btn_frame, "❌ Cancel", edit_window.destroy,
                                         COLORS['danger'], '#A0525A')
        cancel_btn.pack(side='left', padx=5)
    
    def delete_student():
        """Delete selected student"""
        selected = students_tree.selection()
        if not selected:
            messagebox.showwarning("No Selection", "Please select a student to delete!")
            speak_gui("Please select a student")
            return
        
        # Get selected student data
        item = students_tree.item(selected[0])
        student_id = item['values'][0]
        student_name = item['values'][1]
        
        # Confirm deletion
        confirm = messagebox.askyesno("Confirm Deletion", 
                                     f"Are you sure you want to delete:\n\n"
                                     f"ID: {student_id}\n"
                                     f"Name: {student_name}\n\n"
                                     f"⚠️ This will also delete their face embeddings and training images!")
        
        if not confirm:
            return
        
        try:
            # Delete student files
            import shutil
            from utils import STUDENT_CSV, EMBEDDING_DIR, TRAINING_DIR
            
            print(f"\n=== DELETE OPERATION DEBUG ===")
            print(f"Student ID: {student_id}")
            print(f"Student Name: {student_name}")
            print(f"CSV File: {STUDENT_CSV}")
            print(f"CSV Exists: {os.path.exists(STUDENT_CSV)}")
            
            # Delete from StudentDetails CSV (correct file path)
            if os.path.exists(STUDENT_CSV):
                lines = []
                with open(STUDENT_CSV, 'r') as f:
                    lines = f.readlines()
                
                print(f"Total lines before delete: {len(lines)}")
                deleted_count = 0
                
                with open(STUDENT_CSV, 'w') as f:
                    for idx, line in enumerate(lines):
                        # Keep header row (first line) and lines that don't match student_id
                        if idx == 0:
                            f.write(line)
                            print(f"Kept header: {line.strip()}")
                        elif line.startswith(f"{student_id},"):
                            deleted_count += 1
                            print(f"DELETING line: {line.strip()}")
                        else:
                            f.write(line)
                            print(f"Kept line: {line.strip()}")
                
                print(f"Deleted {deleted_count} CSV entries")
            else:
                print(f"WARNING: CSV file not found at {STUDENT_CSV}")
            
            # Delete face embeddings (format: name_id.pkl)
            embedding_file = f"{EMBEDDING_DIR}/{student_name}_{student_id}.pkl"
            print(f"\nEmbedding file: {embedding_file}")
            print(f"Embedding exists: {os.path.exists(embedding_file)}")
            
            if os.path.exists(embedding_file):
                os.remove(embedding_file)
                print(f"✅ Deleted embedding: {embedding_file}")
            else:
                print(f"⚠️ Embedding file not found: {embedding_file}")
            
            # Delete training images folder (format: name_id/)
            training_folder = f"{TRAINING_DIR}/{student_name}_{student_id}"
            print(f"\nTraining folder: {training_folder}")
            print(f"Training folder exists: {os.path.exists(training_folder)}")
            
            if os.path.exists(training_folder):
                shutil.rmtree(training_folder)
                print(f"✅ Deleted training folder: {training_folder}")
            else:
                print(f"⚠️ Training folder not found: {training_folder}")
            
            print("=== DELETE OPERATION COMPLETE ===\n")
            
            # Remove from treeview
            students_tree.delete(selected[0])
            
            messagebox.showinfo("Success", f"Student '{student_name}' (ID: {student_id}) has been deleted!")
            speak_gui(f"Student {student_name} deleted successfully")
            
            # Update header count
            remaining_students = len(students_tree.get_children())
            header_frame.winfo_children()[0].config(
                text=f"👥 Registered Students ({remaining_students} total)"
            )
            
            # Close window if no students left
            if remaining_students == 0:
                messagebox.showinfo("No Students", "No more students in the database.")
                students_window.destroy()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to delete student: {e}")
            speak_gui("Error deleting student")
    
    def refresh_list():
        """Refresh the student list"""
        students_tree.delete(*students_tree.get_children())
        students = get_all_students()
        for student in students:
            students_tree.insert("", "end", values=(student['id'], student['name']))
        
        header_frame.winfo_children()[0].config(
            text=f"👥 Registered Students ({len(students)} total)"
        )
        speak_gui("Student list refreshed")
    
    # Action buttons
    edit_btn = create_modern_button(action_frame, "✏️ Edit Name", edit_student,
                                   COLORS['accent'], '#4C72A0')
    edit_btn.pack(side='left', fill='x', expand=True, padx=2)
    
    delete_btn = create_modern_button(action_frame, "🗑️ Delete Student", delete_student,
                                     COLORS['danger'], '#A0525A')
    delete_btn.pack(side='left', fill='x', expand=True, padx=2)
    
    refresh_btn = create_modern_button(action_frame, "🔄 Refresh", refresh_list,
                                      COLORS['success'], '#8FB376')
    refresh_btn.pack(side='left', fill='x', expand=True, padx=2)
    
    close_btn = create_modern_button(action_frame, "❌ Close", students_window.destroy,
                                    COLORS['text'], COLORS['text_light'])
    close_btn.pack(side='left', fill='x', expand=True, padx=2)
    
    speak_gui(f"Showing {len(students)} registered students")

view_students_btn = create_modern_button(button_frame, "👥 View Registered Students", 
                                        view_existing_students, COLORS['success'], '#8FB376')
view_students_btn.pack(fill='x')

# Additional features section
features_frame = tk.LabelFrame(form_frame, text="📈 Quick Actions", bg=COLORS['white'], 
                              fg=COLORS['text'], font=('Segoe UI', 10, 'bold'),
                              relief='solid', bd=1)
features_frame.pack(fill='x', pady=20)

def open_student_analytics():
    """Open student-specific analytics window"""
    try:
        # Get list of all students
        students = get_all_students()
        if not students:
            messagebox.showinfo("No Students", "No students are registered in the database yet.")
            speak_gui("No students found in database")
            return
        
        # Create student selection window
        analytics_window = tk.Toplevel(window)
        analytics_window.title("Student Analytics")
        analytics_window.geometry('500x600')
        analytics_window.configure(bg=COLORS['light'])
        analytics_window.resizable(False, False)
        
        # Center the window
        analytics_window.transient(window)
        analytics_window.grab_set()
        
        # Title
        title_label = tk.Label(analytics_window, text="📊 Student Analytics Dashboard", 
                              bg=COLORS['light'], fg=COLORS['text'],
                              font=('Segoe UI', 16, 'bold'))
        title_label.pack(pady=20)
        
        # Student selection frame
        selection_frame = tk.Frame(analytics_window, bg=COLORS['light'])
        selection_frame.pack(fill='x', padx=20, pady=10)
        
        tk.Label(selection_frame, text="Select Student:", bg=COLORS['light'], 
                fg=COLORS['text'], font=('Segoe UI', 12, 'bold')).pack(anchor='w')
        
        # Student dropdown
        student_var = tk.StringVar()
        student_dropdown = ttk.Combobox(selection_frame, textvariable=student_var, 
                                       values=students, state='readonly',
                                       font=('Segoe UI', 10))
        student_dropdown.pack(fill='x', pady=5)
        
        # Analytics display frame
        display_frame = tk.Frame(analytics_window, bg=COLORS['white'], 
                                relief='solid', bd=1)
        display_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Analytics text display
        analytics_text = tk.Text(display_frame, bg=COLORS['white'], fg=COLORS['text'],
                                font=('Consolas', 10), wrap=tk.WORD, height=20)
        scrollbar = tk.Scrollbar(display_frame, orient="vertical", command=analytics_text.yview)
        analytics_text.configure(yscrollcommand=scrollbar.set)
        
        analytics_text.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        scrollbar.pack(side="right", fill="y")
        
        def analyze_student():
            """Analyze selected student's attendance data"""
            selected_student = student_var.get()
            if not selected_student:
                messagebox.showwarning("No Selection", "Please select a student first!")
                return
            
            try:
                # Clear previous analysis
                analytics_text.delete(1.0, tk.END)
                analytics_text.insert(tk.END, f"🔍 Analyzing {selected_student}...\n\n")
                analytics_window.update()
                
                # Read attendance files
                attendance_files = []
                attendance_dir = "Attendance"
                for file in os.listdir(attendance_dir):
                    if file.endswith('.csv'):
                        attendance_files.append(os.path.join(attendance_dir, file))
                
                if not attendance_files:
                    analytics_text.insert(tk.END, "❌ No attendance data found!")
                    return
                
                # Analyze student data
                student_records = []
                for file_path in attendance_files:
                    try:
                        with open(file_path, 'r') as f:
                            lines = f.readlines()[1:]  # Skip header
                            for line in lines:
                                if line.strip():
                                    parts = line.strip().split(',')
                                    if len(parts) >= 3 and parts[0] == selected_student:
                                        student_records.append({
                                            'name': parts[0],
                                            'date': parts[1],
                                            'time': parts[2]
                                        })
                    except Exception as e:
                        print(f"Error reading {file_path}: {e}")
                
                # Generate student analytics
                analytics_text.delete(1.0, tk.END)
                
                if not student_records:
                    analytics_text.insert(tk.END, f"📋 STUDENT ANALYTICS: {selected_student}\n")
                    analytics_text.insert(tk.END, "="*50 + "\n\n")
                    analytics_text.insert(tk.END, "❌ No attendance records found for this student.\n")
                    analytics_text.insert(tk.END, "   Student may be registered but has no attendance yet.\n")
                    speak_gui(f"No attendance records found for {selected_student}")
                    return
                
                # Calculate statistics
                total_days = len(student_records)
                dates = [record['date'] for record in student_records]
                times = [record['time'] for record in student_records]
                
                # Parse times for analysis
                late_count = 0
                early_count = 0
                on_time_count = 0
                
                for time_str in times:
                    try:
                        time_parts = time_str.split(':')
                        hour = int(time_parts[0])
                        minute = int(time_parts[1])
                        
                        if hour > 9 or (hour == 9 and minute > 0):
                            late_count += 1
                        elif hour < 8:
                            early_count += 1
                        else:
                            on_time_count += 1
                    except:
                        on_time_count += 1  # Default if time parsing fails
                
                # Find attendance patterns
                from collections import Counter
                date_counter = Counter(dates)
                most_recent = max(dates) if dates else "N/A"
                first_attendance = min(dates) if dates else "N/A"
                
                # Calculate weekday patterns
                weekday_pattern = {}
                for record in student_records:
                    try:
                        date_obj = datetime.strptime(record['date'], '%Y-%m-%d')
                        weekday = date_obj.strftime('%A')
                        weekday_pattern[weekday] = weekday_pattern.get(weekday, 0) + 1
                    except:
                        pass
                
                # Display comprehensive analytics
                analytics_text.insert(tk.END, f"📋 STUDENT ANALYTICS: {selected_student}\n")
                analytics_text.insert(tk.END, "="*50 + "\n\n")
                
                # Basic Statistics
                analytics_text.insert(tk.END, "📊 ATTENDANCE SUMMARY\n")
                analytics_text.insert(tk.END, "-"*25 + "\n")
                analytics_text.insert(tk.END, f"Total Days Present: {total_days}\n")
                analytics_text.insert(tk.END, f"First Attendance: {first_attendance}\n")
                analytics_text.insert(tk.END, f"Most Recent: {most_recent}\n\n")
                
                # Punctuality Analysis
                analytics_text.insert(tk.END, "⏰ PUNCTUALITY ANALYSIS\n")
                analytics_text.insert(tk.END, "-"*25 + "\n")
                analytics_text.insert(tk.END, f"On Time (8:00-9:00 AM): {on_time_count} days\n")
                analytics_text.insert(tk.END, f"Late (After 9:00 AM): {late_count} days\n")
                analytics_text.insert(tk.END, f"Early (Before 8:00 AM): {early_count} days\n")
                
                if total_days > 0:
                    on_time_percentage = (on_time_count / total_days) * 100
                    analytics_text.insert(tk.END, f"Punctuality Rate: {on_time_percentage:.1f}%\n\n")
                
                # Weekday Patterns
                if weekday_pattern:
                    analytics_text.insert(tk.END, "📅 WEEKLY ATTENDANCE PATTERN\n")
                    analytics_text.insert(tk.END, "-"*30 + "\n")
                    for day, count in sorted(weekday_pattern.items()):
                        analytics_text.insert(tk.END, f"{day}: {count} days\n")
                    
                    best_day = max(weekday_pattern, key=weekday_pattern.get)
                    analytics_text.insert(tk.END, f"\nBest Day: {best_day} ({weekday_pattern[best_day]} days)\n\n")
                
                # Recent Attendance (Last 5 records)
                analytics_text.insert(tk.END, "📋 RECENT ATTENDANCE HISTORY\n")
                analytics_text.insert(tk.END, "-"*30 + "\n")
                recent_records = sorted(student_records, key=lambda x: x['date'], reverse=True)[:5]
                for record in recent_records:
                    analytics_text.insert(tk.END, f"{record['date']} at {record['time']}\n")
                
                # Performance Insights
                analytics_text.insert(tk.END, "\n💡 INSIGHTS & RECOMMENDATIONS\n")
                analytics_text.insert(tk.END, "-"*35 + "\n")
                
                if late_count > total_days * 0.3:
                    analytics_text.insert(tk.END, "⚠️ Frequent lateness detected - consider punctuality improvement\n")
                elif late_count == 0:
                    analytics_text.insert(tk.END, "✅ Excellent punctuality - always on time!\n")
                
                if total_days >= 10:
                    analytics_text.insert(tk.END, "✅ Good attendance consistency\n")
                elif total_days >= 5:
                    analytics_text.insert(tk.END, "📈 Moderate attendance - room for improvement\n")
                else:
                    analytics_text.insert(tk.END, "📉 Low attendance - needs attention\n")
                
                speak_gui(f"Analytics completed for {selected_student}")
                
            except Exception as e:
                analytics_text.delete(1.0, tk.END)
                analytics_text.insert(tk.END, f"❌ Error analyzing student data: {e}")
                speak_gui("Error analyzing student data")
        
        # Buttons frame
        buttons_frame = tk.Frame(analytics_window, bg=COLORS['light'])
        buttons_frame.pack(fill='x', padx=20, pady=10)
        
        # Analyze button
        analyze_btn = create_modern_button(buttons_frame, "🔍 Analyze Student", 
                                          analyze_student, COLORS['accent'], '#4C72A0')
        analyze_btn.pack(side='left', fill='x', expand=True, padx=(0, 5))
        
        # Close button
        close_btn = create_modern_button(buttons_frame, "❌ Close", 
                                        analytics_window.destroy, COLORS['danger'], '#A0525A')
        close_btn.pack(side='right', fill='x', expand=True, padx=(5, 0))
        
        speak_gui("Student analytics window opened")
        
    except Exception as e:
        messagebox.showerror("Error", f"Failed to open student analytics: {e}")
        speak_gui("Error opening student analytics")

def open_analytics():
    """Enhanced analytics with smart insights"""
    import subprocess
    try:
        print("🔍 Running smart attendance analytics...")
        speak_gui("Running smart attendance analytics")
        
        # Run the enhanced analytics script with PDF generation
        result = subprocess.run([
            'python', 'attendance_analytics.py', '--generate-pdf'
        ], capture_output=True, text=True, cwd=os.getcwd())
        
        if result.returncode == 0:
            # Parse the output to get key insights
            output_lines = result.stdout.split('\n')
            insights = []
            
            # Extract key insights from the summary section
            in_summary = False
            for line in output_lines:
                if 'SMART INSIGHTS SUMMARY' in line:
                    in_summary = True
                    continue
                elif in_summary and line.strip():
                    if '⏰' in line or '📅' in line or '📋' in line:
                        insights.append(line.strip())
                    elif line.strip().startswith('•'):
                        insights.append('   ' + line.strip())
            
            # Find generated files
            report_file = None
            for line in output_lines:
                if 'Report generated:' in line:
                    report_file = line.split(': ')[-1].strip()
                    break
            
            # Show comprehensive success message
            success_msg = "🎉 Smart Analytics Report Generated!\n\n"
            if insights:
                success_msg += "📊 Key Insights:\n"
                success_msg += "\n".join(insights[:6])  # Limit to first 6 insights
            
            if report_file:
                success_msg += f"\n\n📄 PDF Report: {os.path.basename(report_file)}"
            
            success_msg += "\n\n🚀 Features Included:\n"
            success_msg += "• Top 3 latecomers analysis\n"
            success_msg += "• Weekday attendance trends\n" 
            success_msg += "• Average attendance metrics\n"
            success_msg += "• Professional visualizations\n"
            success_msg += "• Comprehensive PDF report"
            
            messagebox.showinfo("Smart Analytics Complete", success_msg)
            speak_gui("Smart analytics report generated successfully")
            
        else:
            error_msg = f"❌ Analytics failed:\n{result.stderr[:300] if result.stderr else 'Unknown error'}"
            messagebox.showerror("Analytics Error", error_msg)
            speak_gui("Analytics generation failed")
            
    except Exception as e:
        error_msg = f"❌ Error running analytics: {e}"
        messagebox.showerror("Error", error_msg)
        speak_gui("Error running analytics")
        print(f"Analytics error: {e}")

analytics_btn = create_modern_button(features_frame, "🧠 Smart Analytics Report", 
                                    open_analytics, COLORS['success'], '#8FB376')
analytics_btn.pack(fill='x', padx=10, pady=5)

# Student Analytics Button
student_analytics_btn = create_modern_button(features_frame, "👤 Student Analytics", 
                                            open_student_analytics, COLORS['accent'], '#4C72A0')
student_analytics_btn.pack(fill='x', padx=10, pady=5)

# Model Comparison Button
def open_model_comparison():
    """Open model comparison window showing ArcFace vs FaceNet comparison"""
    try:
        # Import here to avoid issues if model_comparison not available
        from model_comparison import ModelComparison
        
        comparison_window = tk.Toplevel(window)
        comparison_window.title("🔬 Face Recognition Model Comparison")
        comparison_window.geometry('900x700')
        comparison_window.configure(bg=COLORS['light'])
        comparison_window.resizable(True, True)
        
        comparison_window.transient(window)
        
        # Title
        title_label = tk.Label(comparison_window, text="🔬 ArcFace vs FaceNet Model Comparison", 
                               bg=COLORS['light'], fg=COLORS['text'],
                               font=('Segoe UI', 14, 'bold'))
        title_label.pack(pady=15)
        
        # Description
        desc_label = tk.Label(comparison_window, 
                              text="Comparing two state-of-the-art face recognition models on your dataset",
                              bg=COLORS['light'], fg=COLORS['text_light'],
                              font=('Segoe UI', 10))
        desc_label.pack(pady=(0, 10))
        
        # Results frame with scrollbar
        results_frame = tk.Frame(comparison_window, bg=COLORS['white'], relief='ridge', bd=1)
        results_frame.pack(fill='both', expand=True, padx=15, pady=10)
        
        # Text widget for results
        results_text = tk.Text(results_frame, bg=COLORS['white'], fg=COLORS['text'],
                              font=('Courier New', 9), wrap='word', padx=10, pady=10)
        scrollbar = tk.Scrollbar(results_frame, orient="vertical", command=results_text.yview)
        results_text.configure(yscrollcommand=scrollbar.set)
        
        results_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Display initial message
        results_text.insert(tk.END, "⏳ Running model comparison...\n")
        results_text.insert(tk.END, "This may take a few minutes. Please wait...\n\n")
        results_text.insert(tk.END, "Processing:\n")
        results_text.insert(tk.END, "• Generating FaceNet embeddings (128-dim)\n")
        results_text.insert(tk.END, "• Generating ArcFace embeddings (512-dim)\n")
        results_text.insert(tk.END, "• Testing accuracy on training data\n")
        results_text.insert(tk.END, "• Measuring inference speed\n")
        results_text.insert(tk.END, "• Computing detailed metrics\n")
        
        results_text.config(state='disabled')
        comparison_window.update()
        
        def run_comparison_in_thread():
            """Run comparison in background thread"""
            try:
                print("\n📊 Starting model comparison...")
                speak_gui("Starting model comparison analysis")
                
                comparison = ModelComparison()
                results = comparison.run_full_comparison(threshold=0.6, num_speed_tests=50)
                
                # Update results in GUI thread
                def update_gui():
                    results_text.config(state='normal')
                    results_text.delete(1.0, tk.END)
                    
                    # Print formatted comparison
                    results_text.insert(tk.END, "="*80 + "\n")
                    results_text.insert(tk.END, "🔬 COMPREHENSIVE MODEL COMPARISON REPORT\n")
                    results_text.insert(tk.END, "="*80 + "\n\n")
                    
                    # Accuracy Comparison
                    results_text.insert(tk.END, "📈 ACCURACY COMPARISON (threshold=0.6)\n")
                    results_text.insert(tk.END, "-"*80 + "\n\n")
                    
                    if 'facenet' in results and 'accuracy' in results['facenet']:
                        fn_acc = results['facenet']['accuracy']
                        results_text.insert(tk.END, "🟦 FaceNet (Inception-ResNet-v1, 128-dim embedding):\n")
                        results_text.insert(tk.END, f"   • Accuracy:          {fn_acc['accuracy']:.2f}%\n")
                        results_text.insert(tk.END, f"   • Precision:         {fn_acc['precision']:.3f}\n")
                        results_text.insert(tk.END, f"   • Recall:            {fn_acc['recall']:.3f}\n")
                        results_text.insert(tk.END, f"   • F1-Score:          {fn_acc['f1_score']:.3f}\n")
                        results_text.insert(tk.END, f"   • True Positives:    {fn_acc['true_positive']}/{fn_acc['total_tests']}\n")
                        results_text.insert(tk.END, f"   • False Positives:   {fn_acc['false_positive']}\n")
                        results_text.insert(tk.END, f"   • False Negatives:   {fn_acc['false_negative']}\n\n")
                    
                    if 'arcface' in results and 'accuracy' in results['arcface']:
                        arc_acc = results['arcface']['accuracy']
                        results_text.insert(tk.END, "🟥 ArcFace (ResNet50, 512-dim embedding):\n")
                        results_text.insert(tk.END, f"   • Accuracy:          {arc_acc['accuracy']:.2f}%\n")
                        results_text.insert(tk.END, f"   • Precision:         {arc_acc['precision']:.3f}\n")
                        results_text.insert(tk.END, f"   • Recall:            {arc_acc['recall']:.3f}\n")
                        results_text.insert(tk.END, f"   • F1-Score:          {arc_acc['f1_score']:.3f}\n")
                        results_text.insert(tk.END, f"   • True Positives:    {arc_acc['true_positive']}/{arc_acc['total_tests']}\n")
                        results_text.insert(tk.END, f"   • False Positives:   {arc_acc['false_positive']}\n")
                        results_text.insert(tk.END, f"   • False Negatives:   {arc_acc['false_negative']}\n\n")
                    
                    # Speed Comparison
                    results_text.insert(tk.END, "-"*80 + "\n")
                    results_text.insert(tk.END, "⚡ SPEED COMPARISON\n")
                    results_text.insert(tk.END, "-"*80 + "\n\n")
                    
                    if 'facenet' in results and 'speed' in results['facenet']:
                        fn_speed = results['facenet']['speed']
                        results_text.insert(tk.END, "🟦 FaceNet Speed (per comparison):\n")
                        results_text.insert(tk.END, f"   • Average Time:     {fn_speed['avg_time_ms']:.3f} ms\n")
                        results_text.insert(tk.END, f"   • Min Time:         {fn_speed['min_time_ms']:.3f} ms\n")
                        results_text.insert(tk.END, f"   • Max Time:         {fn_speed['max_time_ms']:.3f} ms\n")
                        results_text.insert(tk.END, f"   • Tests Performed:  {fn_speed['total_comparisons']}\n\n")
                    
                    if 'arcface' in results and 'speed' in results['arcface']:
                        arc_speed = results['arcface']['speed']
                        results_text.insert(tk.END, "🟥 ArcFace Speed (per comparison):\n")
                        results_text.insert(tk.END, f"   • Average Time:     {arc_speed['avg_time_ms']:.3f} ms\n")
                        results_text.insert(tk.END, f"   • Min Time:         {arc_speed['min_time_ms']:.3f} ms\n")
                        results_text.insert(tk.END, f"   • Max Time:         {arc_speed['max_time_ms']:.3f} ms\n")
                        results_text.insert(tk.END, f"   • Tests Performed:  {arc_speed['total_comparisons']}\n\n")
                    
                    # Feature Comparison
                    results_text.insert(tk.END, "-"*80 + "\n")
                    results_text.insert(tk.END, "🔧 CRITICAL FEATURES COMPARISON\n")
                    results_text.insert(tk.END, "-"*80 + "\n\n")
                    
                    results_text.insert(tk.END, "ARCHITECTURE & DESIGN\n")
                    results_text.insert(tk.END, "  FaceNet:   Inception-ResNet-v1 trained with Triplet Loss\n")
                    results_text.insert(tk.END, "  ArcFace:   ResNet50 trained with Angular Margin Loss\n\n")
                    
                    results_text.insert(tk.END, "EMBEDDING DIMENSIONS\n")
                    results_text.insert(tk.END, "  FaceNet:   128-dimensional embeddings (lightweight, faster)\n")
                    results_text.insert(tk.END, "  ArcFace:   512-dimensional embeddings (more precise, more memory)\n\n")
                    
                    results_text.insert(tk.END, "SIMILARITY METRIC\n")
                    results_text.insert(tk.END, "  FaceNet:   L2 Euclidean distance (threshold: 0.5-0.6)\n")
                    results_text.insert(tk.END, "  ArcFace:   Cosine similarity (threshold: 0.4-0.6)\n\n")
                    
                    results_text.insert(tk.END, "INFERENCE SPEED\n")
                    if 'facenet' in results and 'arcface' in results:
                        fn_speed_avg = results['facenet'].get('speed', {}).get('avg_time_ms', 0)
                        arc_speed_avg = results['arcface'].get('speed', {}).get('avg_time_ms', 0)
                        if fn_speed_avg < arc_speed_avg:
                            results_text.insert(tk.END, f"  FaceNet:   ⚡ FASTER ({fn_speed_avg:.3f}ms)\n")
                            results_text.insert(tk.END, f"  ArcFace:   Slower ({arc_speed_avg:.3f}ms)\n\n")
                        else:
                            results_text.insert(tk.END, f"  FaceNet:   Slower ({fn_speed_avg:.3f}ms)\n")
                            results_text.insert(tk.END, f"  ArcFace:   ⚡ FASTER ({arc_speed_avg:.3f}ms)\n\n")
                    
                    results_text.insert(tk.END, "ACCURACY\n")
                    if 'facenet' in results and 'arcface' in results:
                        fn_acc_val = results['facenet'].get('accuracy', {}).get('accuracy', 0)
                        arc_acc_val = results['arcface'].get('accuracy', {}).get('accuracy', 0)
                        if fn_acc_val > arc_acc_val:
                            results_text.insert(tk.END, f"  FaceNet:   ✅ BETTER ({fn_acc_val:.2f}%)\n")
                            results_text.insert(tk.END, f"  ArcFace:   Lower ({arc_acc_val:.2f}%)\n\n")
                        else:
                            results_text.insert(tk.END, f"  FaceNet:   Lower ({fn_acc_val:.2f}%)\n")
                            results_text.insert(tk.END, f"  ArcFace:   ✅ BETTER ({arc_acc_val:.2f}%)\n\n")
                    
                    # Recommendations
                    results_text.insert(tk.END, "-"*80 + "\n")
                    results_text.insert(tk.END, "💡 RECOMMENDATIONS\n")
                    results_text.insert(tk.END, "-"*80 + "\n\n")
                    
                    if 'facenet' in results and 'arcface' in results:
                        fn_acc_val = results['facenet'].get('accuracy', {}).get('accuracy', 0)
                        arc_acc_val = results['arcface'].get('accuracy', {}).get('accuracy', 0)
                        fn_speed_avg = results['facenet'].get('speed', {}).get('avg_time_ms', float('inf'))
                        arc_speed_avg = results['arcface'].get('speed', {}).get('avg_time_ms', float('inf'))
                        
                        if fn_acc_val > arc_acc_val and fn_speed_avg < arc_speed_avg:
                            results_text.insert(tk.END, "🏆 FaceNet is SUPERIOR\n")
                            results_text.insert(tk.END, "   • Better accuracy\n")
                            results_text.insert(tk.END, "   • Faster inference\n")
                            results_text.insert(tk.END, "   • Recommended: Use FaceNet for this dataset\n\n")
                        elif arc_acc_val > fn_acc_val and arc_speed_avg < fn_speed_avg:
                            results_text.insert(tk.END, "🏆 ArcFace is SUPERIOR\n")
                            results_text.insert(tk.END, "   • Better accuracy\n")
                            results_text.insert(tk.END, "   • Faster inference\n")
                            results_text.insert(tk.END, "   • Recommended: Use ArcFace for this dataset\n\n")
                        elif fn_acc_val > arc_acc_val:
                            results_text.insert(tk.END, "⚖️ FaceNet: Better Accuracy\n")
                            results_text.insert(tk.END, "   • Prioritize accuracy over speed\n")
                            results_text.insert(tk.END, "   • Recommended: Use FaceNet if accuracy is critical\n\n")
                        elif arc_speed_avg < fn_speed_avg:
                            results_text.insert(tk.END, "⚖️ ArcFace: Better Speed\n")
                            results_text.insert(tk.END, "   • Prioritize real-time performance\n")
                            results_text.insert(tk.END, "   • Recommended: Use ArcFace if speed is critical\n\n")
                    
                    results_text.insert(tk.END, "🎯 Use Case Recommendations:\n")
                    results_text.insert(tk.END, "   • Real-time Attendance: Choose the faster model\n")
                    results_text.insert(tk.END, "   • High Accuracy: Choose the model with better F1-score\n")
                    results_text.insert(tk.END, "   • Memory-Constrained: FaceNet (128-dim vs 512-dim)\n")
                    results_text.insert(tk.END, "   • Production: ArcFace (widely adopted, proven)\n")
                    
                    results_text.config(state='disabled')
                    
                    print("✅ Comparison completed!")
                    speak_gui("Model comparison analysis completed successfully")
                
                comparison_window.after(0, update_gui)
                
            except Exception as e:
                def show_error():
                    results_text.config(state='normal')
                    results_text.delete(1.0, tk.END)
                    results_text.insert(tk.END, "❌ ERROR DURING COMPARISON\n\n")
                    results_text.insert(tk.END, f"Error: {str(e)}\n\n")
                    results_text.insert(tk.END, "Possible issues:\n")
                    results_text.insert(tk.END, "• keras-facenet package not installed\n")
                    results_text.insert(tk.END, "• Training images not found\n")
                    results_text.insert(tk.END, "• DeepFace/TensorFlow issues\n\n")
                    results_text.insert(tk.END, "Install requirements:\n")
                    results_text.insert(tk.END, "pip install keras-facenet\n")
                    results_text.insert(tk.END, "pip install deepface\n")
                    results_text.config(state='disabled')
                    speak_gui("Model comparison failed")
                
                comparison_window.after(0, show_error)
                print(f"❌ Comparison error: {e}")
        
        # Run comparison in separate thread
        import threading
        thread = threading.Thread(target=run_comparison_in_thread, daemon=True)
        thread.start()
        
        speak_gui("Model comparison window opened")
        
    except ImportError:
        messagebox.showerror("Missing Module", 
                            "Model comparison module not found.\n\n"
                            "Make sure model_comparison.py exists and model_comparison.py is in the same directory.")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to open model comparison: {e}")
        speak_gui("Error opening model comparison")

model_comparison_btn = create_modern_button(features_frame, "🔬 Compare Models (ArcFace vs FaceNet)", 
                                           open_model_comparison, '#8B608A', '#6B4570')
model_comparison_btn.pack(fill='x', padx=10, pady=5)

# Keyboard shortcuts
def on_key_press(event):
    if event.state & 0x4:  # Ctrl key
        if event.keysym == 'Return':  # Ctrl+Enter
            handle_registration()
        elif event.keysym == 'r':  # Ctrl+R
            clear_form()

window.bind('<Key>', on_key_press)
window.focus_set()

# Tooltips (simple hover text)
def create_tooltip(widget, text):
    def on_enter(event):
        tooltip = tk.Toplevel()
        tooltip.wm_overrideredirect(True)
        tooltip.configure(bg=COLORS['text'])
        label = tk.Label(tooltip, text=text, bg=COLORS['text'], fg=COLORS['white'], 
                        font=('Segoe UI', 9), padx=5, pady=2)
        label.pack()
        x, y, _, _ = widget.bbox("insert")
        x += widget.winfo_rootx() + 25
        y += widget.winfo_rooty() + 25
        tooltip.geometry(f"+{x}+{y}")
        widget.tooltip = tooltip
    
    def on_leave(event):
        if hasattr(widget, 'tooltip'):
            widget.tooltip.destroy()
            del widget.tooltip
    
    widget.bind('<Enter>', on_enter)
    widget.bind('<Leave>', on_leave)

create_tooltip(capture_btn, "Ctrl+Enter: Quick register")
create_tooltip(clear_btn, "Ctrl+R: Clear form")

window.mainloop()
