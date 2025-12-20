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

# Modern color scheme - Clean & Professional
COLORS = {
    'primary': '#1a1a2e',      # Deep navy blue
    'secondary': '#16213e',    # Darker blue
    'accent': '#0f3460',       # Rich blue
    'success': '#00c853',      # Vibrant green
    'warning': '#ffa000',      # Warm orange
    'danger': '#e53935',       # Clean red
    'light': '#f5f6fa',        # Off-white
    'white': '#FFFFFF',
    'text': '#2d3436',
    'text_light': '#636e72',
    'hover_primary': '#0a1128',
    'hover_success': '#00a844',
    'hover_accent': '#0a2647'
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
    """Create a modern styled button with hover effects and shadows"""
    # Button frame for shadow effect
    button_container = tk.Frame(parent, bg=parent['bg'])
    
    button = tk.Button(button_container, text=text, command=command, 
                      bg=bg_color, fg=COLORS['white'],
                      font=('Segoe UI', 11, 'bold'),
                      border=0, relief='flat',
                      padx=25, pady=12,
                      cursor='hand2',
                      activebackground=hover_color if hover_color else bg_color,
                      activeforeground=COLORS['white'],
                      **kwargs)
    button.pack()
    
    if hover_color:
        def on_enter(e):
            button.config(bg=hover_color)
        def on_leave(e):
            button.config(bg=bg_color)
        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)
    
    return button_container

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
window.geometry('1280x800')
window.configure(background=COLORS['light'])
window.resizable(True, True)

# Set window icon (optional - will use default if not available)
try:
    window.iconbitmap(default='')  # Can add custom icon later
except:
    pass

# Configure modern fonts
title_font = font.Font(family='Segoe UI', size=28, weight='bold')
header_font = font.Font(family='Segoe UI', size=16, weight='bold')
body_font = font.Font(family='Segoe UI', size=11)
button_font = font.Font(family='Segoe UI', size=10, weight='bold')

# Main title with modern gradient styling
title_frame = tk.Frame(window, bg=COLORS['primary'], height=90)
title_frame.pack(fill='x', padx=0, pady=0)
title_frame.pack_propagate(False)

title = tk.Label(title_frame, text="🎯 Face Recognition Attendance System", 
                bg=COLORS['primary'], fg=COLORS['white'], font=title_font)
title.pack(pady=28)

# Subtitle for extra polish
subtitle = tk.Label(title_frame, text="Smart. Secure. Simple.", 
                   bg=COLORS['primary'], fg='#95a5a6', font=('Segoe UI', 10, 'italic'))
subtitle.place(relx=0.5, rely=0.75, anchor='center')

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
left_header = tk.Frame(left_panel, bg=COLORS['accent'], height=55)
left_header.pack(fill='x')
left_header.pack_propagate(False)

tk.Label(left_header, text="📊 Live Attendance Monitor", 
         bg=COLORS['accent'], fg=COLORS['white'], font=header_font).pack(pady=15)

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
                                face_recog.start, COLORS['success'], COLORS['hover_success'])
start_btn.pack(side='left', padx=(0, 10), fill='x', expand=True)

stop_btn = create_modern_button(controls_frame, "⏹️ Stop Attendance", 
                               face_recog.stop, COLORS['danger'], '#c62828')
stop_btn.pack(side='left', padx=(0, 10), fill='x', expand=True)

quit_btn = create_modern_button(controls_frame, "❌ Exit Application", 
                               window.quit, COLORS['text'], COLORS['text_light'])
quit_btn.pack(side='left', fill='x', expand=True)

# ---------------- Modern Right Panel (Student Registration) ----------------
right_panel = tk.Frame(main_frame, bg=COLORS['white'], relief='solid', bd=1)
right_panel.pack(side='right', fill='both', expand=True)

# Right panel header
right_header = tk.Frame(right_panel, bg=COLORS['warning'], height=55)
right_header.pack(fill='x')
right_header.pack_propagate(False)

tk.Label(right_header, text="👤 Student Registration", 
         bg=COLORS['warning'], fg=COLORS['white'], font=header_font).pack(pady=15)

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

# Instructions with modern card-like appearance
instructions_card = tk.Frame(form_frame, bg='#e3f2fd', relief='flat', bd=1)
instructions_card.pack(fill='x', pady=(20, 25), padx=20)

instructions = tk.Label(instructions_card, 
                       text="Register a new student by entering their details below.\nThe system will capture 30 photos for accurate recognition.",
                       bg='#e3f2fd', fg=COLORS['text'], 
                       font=('Segoe UI', 10), justify='left', padx=15, pady=15)
instructions.pack(fill='x')

# Student ID field with modern styling
id_label_frame = tk.Frame(form_frame, bg=COLORS['white'])
id_label_frame.pack(fill='x', padx=20, pady=(5, 0))

tk.Label(id_label_frame, text="🆔 Student ID", bg=COLORS['white'], fg=COLORS['text'], 
         font=('Segoe UI', 11, 'bold')).pack(anchor='w')
tk.Label(id_label_frame, text="Enter a unique alphanumeric ID", bg=COLORS['white'], fg=COLORS['text_light'], 
         font=('Segoe UI', 9)).pack(anchor='w')

id_frame = tk.Frame(form_frame, bg=COLORS['white'])
id_frame.pack(fill='x', pady=(5, 15), padx=20)

id_entry = tk.Entry(id_frame, font=('Segoe UI', 12), relief='solid', bd=2, 
                   bg=COLORS['white'], fg=COLORS['text'],
                   highlightthickness=1, highlightbackground='#bdc3c7',
                   highlightcolor=COLORS['accent'])
id_entry.pack(fill='x', ipady=10)

# Student Name field with modern styling
name_label_frame = tk.Frame(form_frame, bg=COLORS['white'])
name_label_frame.pack(fill='x', padx=20, pady=(5, 0))

tk.Label(name_label_frame, text="👤 Student Name", bg=COLORS['white'], fg=COLORS['text'], 
         font=('Segoe UI', 11, 'bold')).pack(anchor='w')
tk.Label(name_label_frame, text="Enter the full name of the student", bg=COLORS['white'], fg=COLORS['text_light'], 
         font=('Segoe UI', 9)).pack(anchor='w')

name_frame = tk.Frame(form_frame, bg=COLORS['white'])
name_frame.pack(fill='x', pady=(5, 20), padx=20)

name_entry = tk.Entry(name_frame, font=('Segoe UI', 12), relief='solid', bd=2,
                     bg=COLORS['white'], fg=COLORS['text'],
                     highlightthickness=1, highlightbackground='#bdc3c7',
                     highlightcolor=COLORS['accent'])
name_entry.pack(fill='x', ipady=10)

# Action buttons with modern styling
button_frame = tk.Frame(form_frame, bg=COLORS['white'])
button_frame.pack(fill='x', pady=15, padx=20)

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
                                  handle_registration, COLORS['accent'], COLORS['hover_accent'])
capture_btn.pack(fill='x', pady=(0, 12))

clear_btn = create_modern_button(button_frame, "🗑️ Clear Form", 
                                clear_form, COLORS['text_light'], COLORS['text'])
clear_btn.pack(fill='x', pady=(0, 12))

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
                                        view_existing_students, COLORS['success'], COLORS['hover_success'])
view_students_btn.pack(fill='x')

# Additional features section with modern card design
features_frame = tk.LabelFrame(form_frame, text="📈 Quick Actions", bg=COLORS['white'], 
                              fg=COLORS['text'], font=('Segoe UI', 11, 'bold'),
                              relief='solid', bd=2, padx=5, pady=5)
features_frame.pack(fill='x', pady=20, padx=20)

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
        
        # Create student name list and mapping
        student_names = [f"{s['name']} (ID: {s['id']})" for s in students]
        student_name_map = {f"{s['name']} (ID: {s['id']})": s['name'] for s in students}
        
        # Student dropdown
        student_var = tk.StringVar()
        student_dropdown = ttk.Combobox(selection_frame, textvariable=student_var, 
                                       values=student_names, state='readonly',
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
            selected_display = student_var.get()
            if not selected_display:
                messagebox.showwarning("No Selection", "Please select a student first!")
                return
            
            # Debug: Print what was selected
            print(f"DEBUG: Selected from dropdown: '{selected_display}'")
            print(f"DEBUG: Available mappings: {list(student_name_map.keys())}")
            
            # Get the actual student name from the mapping
            selected_student = student_name_map.get(selected_display)
            print(f"DEBUG: Mapped to student name: '{selected_student}'")
            
            if not selected_student:
                messagebox.showerror("Error", f"Could not identify selected student!\n\nSelected: {selected_display}\nAvailable: {list(student_name_map.keys())}")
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
                
                # Get student ID for matching
                selected_student_id = None
                for s in students:
                    if s['name'] == selected_student:
                        selected_student_id = s['id']
                        break
                
                print(f"DEBUG: Looking for student '{selected_student}' with ID '{selected_student_id}'")
                
                # Analyze student data - check multiple name formats
                student_records = []
                for file_path in attendance_files:
                    try:
                        with open(file_path, 'r') as f:
                            lines = f.readlines()[1:]  # Skip header
                            for line in lines:
                                if line.strip():
                                    parts = line.strip().split(',')
                                    if len(parts) >= 3:
                                        attendance_name = parts[0]
                                        
                                        # Check if name matches in any format:
                                        # 1. Exact match: "Sharvesh"
                                        # 2. Name_ID format: "Sharvesh_126"
                                        # 3. Name starts with student name
                                        name_matches = (
                                            attendance_name == selected_student or
                                            attendance_name == f"{selected_student}_{selected_student_id}" or
                                            attendance_name.startswith(f"{selected_student}_")
                                        )
                                        
                                        if name_matches:
                                            student_records.append({
                                                'name': attendance_name,
                                                'date': parts[1],
                                                'time': parts[2]
                                            })
                                            print(f"DEBUG: Found match - {attendance_name} on {parts[1]}")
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
    """Enhanced analytics with modern GUI display"""
    try:
        print("🔍 Running smart attendance analytics...")
        speak_gui("Running smart attendance analytics")
        
        # Create analytics window
        analytics_window = tk.Toplevel(window)
        analytics_window.title("📊 Smart Attendance Analytics")
        analytics_window.geometry('900x700')
        analytics_window.configure(bg=COLORS['light'])
        analytics_window.resizable(True, True)
        analytics_window.transient(window)
        
        # Header
        header_frame = tk.Frame(analytics_window, bg=COLORS['primary'], height=70)
        header_frame.pack(fill='x')
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="📊 Smart Attendance Analytics", 
                bg=COLORS['primary'], fg=COLORS['white'], 
                font=('Segoe UI', 18, 'bold')).pack(pady=20)
        
        # Content frame with scrollbar
        content_frame = tk.Frame(analytics_window, bg=COLORS['white'])
        content_frame.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Text widget for analytics display
        analytics_text = tk.Text(content_frame, bg=COLORS['white'], fg=COLORS['text'],
                                font=('Consolas', 10), wrap='word', padx=15, pady=15)
        scrollbar = tk.Scrollbar(content_frame, orient="vertical", command=analytics_text.yview)
        analytics_text.configure(yscrollcommand=scrollbar.set)
        
        analytics_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Show loading message
        analytics_text.insert(tk.END, "⏳ Analyzing attendance data...\n\n")
        analytics_text.insert(tk.END, "Please wait while we generate insights...\n")
        analytics_window.update()
        
        def run_analytics_thread():
            """Run analytics in background thread"""
            try:
                import pandas as pd
                import glob
                from collections import Counter
                
                # Read attendance files
                attendance_dir = "Attendance"
                pattern = os.path.join(attendance_dir, '*.csv')
                files = glob.glob(pattern)
                
                if not files:
                    def show_error():
                        analytics_text.delete(1.0, tk.END)
                        analytics_text.insert(tk.END, "❌ No attendance files found!\n\n")
                        analytics_text.insert(tk.END, f"Searched in: {attendance_dir}\n")
                    analytics_window.after(0, show_error)
                    return
                
                # Combine all attendance data
                all_records = []
                for f in files:
                    try:
                        df = pd.read_csv(f)
                        if not df.empty:
                            for _, row in df.iterrows():
                                all_records.append({
                                    'name': row['Name'],
                                    'date': row['Date'],
                                    'time': row['Time']
                                })
                    except Exception as e:
                        print(f"Error reading {f}: {e}")
                
                if not all_records:
                    def show_error():
                        analytics_text.delete(1.0, tk.END)
                        analytics_text.insert(tk.END, "❌ No attendance records found!\n")
                    analytics_window.after(0, show_error)
                    return
                
                # Calculate statistics
                total_records = len(all_records)
                unique_students = len(set(r['name'] for r in all_records))
                unique_dates = len(set(r['date'] for r in all_records))
                
                # Student attendance frequency
                student_counts = Counter(r['name'] for r in all_records)
                most_regular = student_counts.most_common(3)
                
                # Date with highest attendance
                date_counts = Counter(r['date'] for r in all_records)
                best_date, best_count = date_counts.most_common(1)[0] if date_counts else ("N/A", 0)
                worst_date, worst_count = date_counts.most_common()[-1] if date_counts else ("N/A", 0)
                
                # Late arrivals analysis (after 9 AM)
                late_students = {}
                ontime_students = {}
                
                for record in all_records:
                    try:
                        time_parts = record['time'].split(':')
                        hour = int(time_parts[0])
                        minute = int(time_parts[1])
                        
                        if hour >= 9:
                            late_students[record['name']] = late_students.get(record['name'], 0) + 1
                        else:
                            ontime_students[record['name']] = ontime_students.get(record['name'], 0) + 1
                    except:
                        pass
                
                top_latecomers = sorted(late_students.items(), key=lambda x: x[1], reverse=True)[:3]
                
                # Weekday analysis
                weekday_counts = {}
                for record in all_records:
                    try:
                        date_obj = datetime.strptime(record['date'], '%Y-%m-%d')
                        weekday = date_obj.strftime('%A')
                        weekday_counts[weekday] = weekday_counts.get(weekday, 0) + 1
                    except:
                        pass
                
                best_weekday = max(weekday_counts.items(), key=lambda x: x[1]) if weekday_counts else ("N/A", 0)
                worst_weekday = min(weekday_counts.items(), key=lambda x: x[1]) if weekday_counts else ("N/A", 0)
                
                # Display results in GUI
                def update_gui():
                    analytics_text.delete(1.0, tk.END)
                    
                    analytics_text.insert(tk.END, "="*70 + "\n")
                    analytics_text.insert(tk.END, "       📊 SMART ATTENDANCE ANALYTICS REPORT\n")
                    analytics_text.insert(tk.END, "="*70 + "\n\n")
                    
                    # Overall Statistics
                    analytics_text.insert(tk.END, "📈 OVERALL STATISTICS\n")
                    analytics_text.insert(tk.END, "-"*70 + "\n")
                    analytics_text.insert(tk.END, f"Total Attendance Records: {total_records}\n")
                    analytics_text.insert(tk.END, f"Unique Students: {unique_students}\n")
                    analytics_text.insert(tk.END, f"Tracking Period: {unique_dates} days\n")
                    analytics_text.insert(tk.END, f"Average Daily Attendance: {total_records / unique_dates:.1f} students\n\n")
                    
                    # Attendance Patterns
                    analytics_text.insert(tk.END, "📅 ATTENDANCE PATTERNS\n")
                    analytics_text.insert(tk.END, "-"*70 + "\n")
                    analytics_text.insert(tk.END, f"Best Attendance Date: {best_date} ({best_count} students)\n")
                    analytics_text.insert(tk.END, f"Lowest Attendance Date: {worst_date} ({worst_count} students)\n")
                    analytics_text.insert(tk.END, f"Best Weekday: {best_weekday[0]} ({best_weekday[1]} records)\n")
                    analytics_text.insert(tk.END, f"Lowest Weekday: {worst_weekday[0]} ({worst_weekday[1]} records)\n\n")
                    
                    # Most Regular Students
                    analytics_text.insert(tk.END, "🏆 TOP 3 MOST REGULAR STUDENTS\n")
                    analytics_text.insert(tk.END, "-"*70 + "\n")
                    for i, (name, count) in enumerate(most_regular, 1):
                        percentage = (count / unique_dates * 100)
                        analytics_text.insert(tk.END, f"{i}. {name}: {count} days ({percentage:.1f}% attendance rate)\n")
                    analytics_text.insert(tk.END, "\n")
                    
                    # Late Arrivals Analysis
                    analytics_text.insert(tk.END, "⏰ LATE ARRIVALS ANALYSIS (After 9:00 AM)\n")
                    analytics_text.insert(tk.END, "-"*70 + "\n")
                    total_late = sum(late_students.values())
                    total_ontime = sum(ontime_students.values())
                    late_rate = (total_late / total_records * 100) if total_records > 0 else 0
                    
                    analytics_text.insert(tk.END, f"Total Late Arrivals: {total_late} ({late_rate:.1f}%)\n")
                    analytics_text.insert(tk.END, f"Total On-Time Arrivals: {total_ontime}\n\n")
                    
                    if top_latecomers:
                        analytics_text.insert(tk.END, "Top 3 Frequent Latecomers:\n")
                        for i, (name, count) in enumerate(top_latecomers, 1):
                            total_attendance = student_counts.get(name, 0)
                            late_percentage = (count / total_attendance * 100) if total_attendance > 0 else 0
                            analytics_text.insert(tk.END, f"  {i}. {name}: {count} late arrivals ({late_percentage:.1f}% of their attendance)\n")
                    else:
                        analytics_text.insert(tk.END, "✅ No late arrivals recorded - Excellent punctuality!\n")
                    analytics_text.insert(tk.END, "\n")
                    
                    # Recommendations
                    analytics_text.insert(tk.END, "💡 INSIGHTS & RECOMMENDATIONS\n")
                    analytics_text.insert(tk.END, "-"*70 + "\n")
                    
                    avg_attendance_rate = (total_records / (unique_students * unique_dates) * 100) if unique_students > 0 else 0
                    
                    if avg_attendance_rate >= 80:
                        analytics_text.insert(tk.END, "✅ Excellent attendance rate! Keep up the good work.\n")
                    elif avg_attendance_rate >= 60:
                        analytics_text.insert(tk.END, "📈 Good attendance rate, but there's room for improvement.\n")
                    else:
                        analytics_text.insert(tk.END, "⚠️ Low attendance rate - needs attention and improvement.\n")
                    
                    if late_rate > 20:
                        analytics_text.insert(tk.END, "⏰ High late arrival rate - consider implementing punctuality measures.\n")
                    elif late_rate > 10:
                        analytics_text.insert(tk.END, "⏰ Moderate late arrival rate - encourage students to arrive on time.\n")
                    else:
                        analytics_text.insert(tk.END, "✅ Excellent punctuality across the board!\n")
                    
                    analytics_text.insert(tk.END, f"\n📊 Overall Attendance Rate: {avg_attendance_rate:.1f}%\n")
                    
                    analytics_text.insert(tk.END, "\n" + "="*70 + "\n")
                    analytics_text.insert(tk.END, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    analytics_text.insert(tk.END, "="*70 + "\n")
                
                analytics_window.after(0, update_gui)
                speak_gui("Analytics completed successfully")
                
            except Exception as e:
                def show_error():
                    analytics_text.delete(1.0, tk.END)
                    analytics_text.insert(tk.END, "❌ ERROR GENERATING ANALYTICS\n\n")
                    analytics_text.insert(tk.END, f"Error: {str(e)}\n\n")
                    analytics_text.insert(tk.END, "Please ensure:\n")
                    analytics_text.insert(tk.END, "• Attendance files exist in Attendance folder\n")
                    analytics_text.insert(tk.END, "• Files are in proper CSV format\n")
                    analytics_text.insert(tk.END, "• pandas is installed (pip install pandas)\n")
                analytics_window.after(0, show_error)
                speak_gui("Analytics generation failed")
        
        # Run analytics in separate thread
        import threading
        thread = threading.Thread(target=run_analytics_thread, daemon=True)
        thread.start()
        
        # Close button
        button_frame = tk.Frame(analytics_window, bg=COLORS['light'])
        button_frame.pack(fill='x', padx=15, pady=10)
        
        close_btn = create_modern_button(button_frame, "❌ Close", 
                                        analytics_window.destroy, COLORS['danger'], '#c62828')
        close_btn.pack(side='right')
        
    except Exception as e:
        messagebox.showerror("Error", f"Failed to open analytics: {e}")
        speak_gui("Error opening analytics")
        print(f"Analytics error: {e}")

analytics_btn = create_modern_button(features_frame, "🧠 Smart Analytics Report", 
                                    open_analytics, COLORS['success'], COLORS['hover_success'])
analytics_btn.pack(fill='x', padx=10, pady=8)

# Student Analytics Button
student_analytics_btn = create_modern_button(features_frame, "👤 Student Analytics", 
                                            open_student_analytics, COLORS['accent'], COLORS['hover_accent'])
student_analytics_btn.pack(fill='x', padx=10, pady=8)

# Admin Panel Button
def open_admin_panel():
    """Open comprehensive admin panel for student management"""
    try:
        # Get list of all students
        students = get_all_students()
        
        # Create admin window
        admin_window = tk.Toplevel(window)
        admin_window.title("🔐 Admin Control Panel")
        admin_window.geometry('1000x750')
        admin_window.configure(bg=COLORS['light'])
        admin_window.resizable(True, True)
        admin_window.transient(window)
        admin_window.grab_set()
        
        # Header
        header_frame = tk.Frame(admin_window, bg=COLORS['danger'], height=70)
        header_frame.pack(fill='x')
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="🔐 ADMIN CONTROL PANEL", 
                bg=COLORS['danger'], fg=COLORS['white'], 
                font=('Segoe UI', 18, 'bold')).pack(pady=20)
        
        # Main content area with tabs
        main_frame = tk.Frame(admin_window, bg=COLORS['light'])
        main_frame.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Left panel - Student list
        left_panel = tk.Frame(main_frame, bg=COLORS['white'], relief='solid', bd=2)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        tk.Label(left_panel, text="📋 Registered Students", 
                bg=COLORS['white'], fg=COLORS['text'], 
                font=('Segoe UI', 14, 'bold')).pack(pady=10)
        
        # Student treeview
        tree_frame = tk.Frame(left_panel, bg=COLORS['white'])
        tree_frame.pack(fill='both', expand=True, padx=10, pady=5)
        
        columns = ('ID', 'Name', 'Attendance')
        students_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=15)
        
        students_tree.heading('ID', text='Student ID')
        students_tree.heading('Name', text='Student Name')
        students_tree.heading('Attendance', text='Attendance %')
        
        students_tree.column('ID', width=100, anchor='center')
        students_tree.column('Name', width=180, anchor='w')
        students_tree.column('Attendance', width=120, anchor='center')
        
        tree_scrollbar = ttk.Scrollbar(tree_frame, orient='vertical', command=students_tree.yview)
        students_tree.configure(yscrollcommand=tree_scrollbar.set)
        
        students_tree.pack(side='left', fill='both', expand=True)
        tree_scrollbar.pack(side='right', fill='y')
        
        def calculate_attendance_percentage(student_name, student_id):
            """Calculate attendance percentage for a student"""
            try:
                import glob
                attendance_dir = "Attendance"
                pattern = os.path.join(attendance_dir, '*.csv')
                files = glob.glob(pattern)
                
                if not files:
                    return "0%"
                
                # Count total days and student attendance
                total_days = len(files)
                attended_days = 0
                
                for file_path in files:
                    try:
                        with open(file_path, 'r') as f:
                            content = f.read()
                            # Check for various name formats
                            if (student_name in content or 
                                f"{student_name}_{student_id}" in content):
                                attended_days += 1
                    except:
                        pass
                
                percentage = (attended_days / total_days * 100) if total_days > 0 else 0
                return f"{percentage:.1f}%"
            except:
                return "N/A"
        
        def refresh_student_list():
            """Refresh the student list with attendance data"""
            students_tree.delete(*students_tree.get_children())
            students = get_all_students()
            for student in students:
                attendance = calculate_attendance_percentage(student['name'], student['id'])
                students_tree.insert("", "end", values=(student['id'], student['name'], attendance))
        
        # Populate student list
        refresh_student_list()
        
        # Right panel - Admin actions
        right_panel = tk.Frame(main_frame, bg=COLORS['white'], relief='solid', bd=2)
        right_panel.pack(side='right', fill='both', expand=True)
        
        tk.Label(right_panel, text="⚙️ Admin Actions", 
                bg=COLORS['white'], fg=COLORS['text'], 
                font=('Segoe UI', 14, 'bold')).pack(pady=10)
        
        # Scrollable actions frame
        actions_canvas = tk.Canvas(right_panel, bg=COLORS['white'], highlightthickness=0)
        actions_scrollbar = ttk.Scrollbar(right_panel, orient="vertical", command=actions_canvas.yview)
        actions_frame = tk.Frame(actions_canvas, bg=COLORS['white'])
        
        actions_frame.bind(
            "<Configure>",
            lambda e: actions_canvas.configure(scrollregion=actions_canvas.bbox("all"))
        )
        
        actions_canvas.create_window((0, 0), window=actions_frame, anchor="nw")
        actions_canvas.configure(yscrollcommand=actions_scrollbar.set)
        
        actions_canvas.pack(side="left", fill="both", expand=True, padx=10)
        actions_scrollbar.pack(side="right", fill="y")
        
        # === ADMIN ACTION 1: Delete Student ===
        delete_section = tk.LabelFrame(actions_frame, text="🗑️ Delete Student", 
                                      bg=COLORS['white'], fg=COLORS['danger'],
                                      font=('Segoe UI', 11, 'bold'), padx=10, pady=10)
        delete_section.pack(fill='x', pady=10, padx=10)
        
        def delete_selected_student():
            selected = students_tree.selection()
            if not selected:
                messagebox.showwarning("No Selection", "Please select a student to delete!")
                return
            
            item = students_tree.item(selected[0])
            student_id = item['values'][0]
            student_name = item['values'][1]
            
            confirm = messagebox.askyesno("Confirm Deletion",
                                         f"⚠️ DELETE STUDENT?\n\n"
                                         f"ID: {student_id}\n"
                                         f"Name: {student_name}\n\n"
                                         f"This will permanently delete:\n"
                                         f"• Student record\n"
                                         f"• Face embeddings\n"
                                         f"• Training images\n"
                                         f"• All attendance records\n\n"
                                         f"This action CANNOT be undone!")
            
            if not confirm:
                return
            
            try:
                import shutil
                from utils import STUDENT_CSV, EMBEDDING_DIR, TRAINING_DIR
                
                print(f"\n=== DELETE OPERATION START ===")
                print(f"Student ID: {student_id}")
                print(f"Student Name: {student_name}")
                
                # Delete from CSV with improved logic
                if os.path.exists(STUDENT_CSV):
                    print(f"CSV File: {STUDENT_CSV}")
                    lines = []
                    with open(STUDENT_CSV, 'r') as f:
                        lines = f.readlines()
                    
                    print(f"Total lines before delete: {len(lines)}")
                    deleted_count = 0
                    
                    with open(STUDENT_CSV, 'w') as f:
                        for idx, line in enumerate(lines):
                            # Keep header row (first line)
                            if idx == 0:
                                f.write(line)
                                print(f"Kept header: {line.strip()}")
                                continue
                            
                            # Parse the line to check ID
                            parts = line.strip().split(',')
                            if len(parts) >= 2:
                                line_id = parts[0].strip()
                                line_name = parts[1].strip()
                                
                                # Check if this is the student to delete
                                # Handle both "085" and "85" formats
                                if line_id == str(student_id) or line_id == str(student_id).zfill(3) or int(line_id) == int(student_id):
                                    deleted_count += 1
                                    print(f"DELETING line: {line.strip()}")
                                else:
                                    f.write(line)
                                    print(f"Kept line: {line.strip()}")
                            elif line.strip():  # Non-empty line without proper format
                                f.write(line)
                                print(f"Kept other line: {line.strip()}")
                    
                    print(f"Deleted {deleted_count} CSV entries")
                else:
                    print(f"WARNING: CSV file not found at {STUDENT_CSV}")
                
                # Delete embeddings
                embedding_file = f"{EMBEDDING_DIR}/{student_name}_{student_id}.pkl"
                print(f"\nEmbedding file: {embedding_file}")
                if os.path.exists(embedding_file):
                    os.remove(embedding_file)
                    print(f"✅ Deleted embedding")
                else:
                    print(f"⚠️ Embedding file not found")
                
                # Delete training folder
                training_folder = f"{TRAINING_DIR}/{student_name}_{student_id}"
                print(f"\nTraining folder: {training_folder}")
                if os.path.exists(training_folder):
                    shutil.rmtree(training_folder)
                    print(f"✅ Deleted training folder")
                else:
                    print(f"⚠️ Training folder not found")
                
                # Delete from attendance records
                attendance_dir = "Attendance"
                if os.path.exists(attendance_dir):
                    print(f"\nCleaning attendance records...")
                    for file in os.listdir(attendance_dir):
                        if file.endswith('.csv'):
                            file_path = os.path.join(attendance_dir, file)
                            try:
                                lines = []
                                with open(file_path, 'r') as f:
                                    lines = f.readlines()
                                
                                with open(file_path, 'w') as f:
                                    for line in lines:
                                        # Keep header and lines that don't match student
                                        if not (student_name in line or f"{student_name}_{student_id}" in line) or line.startswith('Name,'):
                                            f.write(line)
                                print(f"  Cleaned: {file}")
                            except Exception as e:
                                print(f"  Error cleaning {file}: {e}")
                
                print("=== DELETE OPERATION COMPLETE ===\n")
                
                refresh_student_list()
                messagebox.showinfo("Success", f"✅ Student '{student_name}' (ID: {student_id}) deleted successfully!\n\nAll records have been removed.")
                speak_gui(f"Student {student_name} deleted")
                
            except Exception as e:
                print(f"ERROR during deletion: {e}")
                import traceback
                traceback.print_exc()
                messagebox.showerror("Error", f"Failed to delete student: {e}")
        
        tk.Label(delete_section, text="Select a student from the list and click delete",
                bg=COLORS['white'], fg=COLORS['text_light'], font=('Segoe UI', 9)).pack()
        
        delete_btn = create_modern_button(delete_section, "🗑️ Delete Selected Student",
                                         delete_selected_student, COLORS['danger'], '#c62828')
        delete_btn.pack(pady=5)
        
        # === ADMIN ACTION 2: Edit Student Data ===
        edit_section = tk.LabelFrame(actions_frame, text="✏️ Edit Student Data",
                                    bg=COLORS['white'], fg=COLORS['accent'],
                                    font=('Segoe UI', 11, 'bold'), padx=10, pady=10)
        edit_section.pack(fill='x', pady=10, padx=10)
        
        def edit_selected_student():
            selected = students_tree.selection()
            if not selected:
                messagebox.showwarning("No Selection", "Please select a student to edit!")
                return
            
            item = students_tree.item(selected[0])
            old_id = item['values'][0]
            old_name = item['values'][1]
            
            # Create edit dialog
            edit_dialog = tk.Toplevel(admin_window)
            edit_dialog.title("Edit Student")
            edit_dialog.geometry('450x250')
            edit_dialog.configure(bg=COLORS['light'])
            edit_dialog.transient(admin_window)
            edit_dialog.grab_set()
            
            tk.Label(edit_dialog, text=f"✏️ Edit Student: {old_id}",
                    bg=COLORS['light'], fg=COLORS['text'],
                    font=('Segoe UI', 14, 'bold')).pack(pady=15)
            
            # New Name field
            name_frame = tk.Frame(edit_dialog, bg=COLORS['light'])
            name_frame.pack(pady=10, padx=30, fill='x')
            
            tk.Label(name_frame, text="New Name:", bg=COLORS['light'],
                    fg=COLORS['text'], font=('Segoe UI', 11)).pack(anchor='w')
            
            name_var = tk.StringVar(value=old_name)
            name_entry = tk.Entry(name_frame, textvariable=name_var,
                                 font=('Segoe UI', 12), width=35)
            name_entry.pack(fill='x', pady=5)
            name_entry.select_range(0, tk.END)
            name_entry.focus()
            
            def save_changes():
                new_name = name_var.get().strip()
                if not new_name or len(new_name) < 2:
                    messagebox.showerror("Invalid Name", "Name must be at least 2 characters!")
                    return
                
                try:
                    from utils import save_student
                    save_student(old_id, new_name, update_mode=True)
                    
                    refresh_student_list()
                    messagebox.showinfo("Success", f"✅ Student updated to '{new_name}'!")
                    speak_gui(f"Student updated to {new_name}")
                    edit_dialog.destroy()
                    
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to update student: {e}")
            
            btn_frame = tk.Frame(edit_dialog, bg=COLORS['light'])
            btn_frame.pack(pady=20)
            
            save_btn = create_modern_button(btn_frame, "✅ Save Changes", save_changes,
                                           COLORS['success'], COLORS['hover_success'])
            save_btn.pack(side='left', padx=5)
            
            cancel_btn = create_modern_button(btn_frame, "❌ Cancel", edit_dialog.destroy,
                                             COLORS['danger'], '#c62828')
            cancel_btn.pack(side='left', padx=5)
        
        tk.Label(edit_section, text="Change student name and update records",
                bg=COLORS['white'], fg=COLORS['text_light'], font=('Segoe UI', 9)).pack()
        
        edit_btn = create_modern_button(edit_section, "✏️ Edit Selected Student",
                                        edit_selected_student, COLORS['accent'], COLORS['hover_accent'])
        edit_btn.pack(pady=5)
        
        # === ADMIN ACTION 3: Modify Attendance Records ===
        attendance_section = tk.LabelFrame(actions_frame, text="📝 Modify Attendance",
                                          bg=COLORS['white'], fg=COLORS['warning'],
                                          font=('Segoe UI', 11, 'bold'), padx=10, pady=10)
        attendance_section.pack(fill='x', pady=10, padx=10)
        
        def modify_attendance():
            selected = students_tree.selection()
            if not selected:
                messagebox.showwarning("No Selection", "Please select a student first!")
                return
            
            item = students_tree.item(selected[0])
            student_id = item['values'][0]
            student_name = item['values'][1]
            
            # Create attendance modification dialog
            att_dialog = tk.Toplevel(admin_window)
            att_dialog.title("Modify Attendance")
            att_dialog.geometry('500x400')
            att_dialog.configure(bg=COLORS['light'])
            att_dialog.transient(admin_window)
            att_dialog.grab_set()
            
            tk.Label(att_dialog, text=f"📝 Modify Attendance: {student_name}",
                    bg=COLORS['light'], fg=COLORS['text'],
                    font=('Segoe UI', 14, 'bold')).pack(pady=15)
            
            # Action selection
            action_frame = tk.Frame(att_dialog, bg=COLORS['white'], relief='solid', bd=1)
            action_frame.pack(pady=10, padx=20, fill='x')
            
            tk.Label(action_frame, text="Select Action:", bg=COLORS['white'],
                    fg=COLORS['text'], font=('Segoe UI', 11, 'bold')).pack(pady=10)
            
            action_var = tk.StringVar(value="add")
            
            tk.Radiobutton(action_frame, text="➕ Add Attendance Record", variable=action_var,
                          value="add", bg=COLORS['white'], font=('Segoe UI', 10)).pack(anchor='w', padx=20)
            tk.Radiobutton(action_frame, text="➖ Remove Attendance Record", variable=action_var,
                          value="remove", bg=COLORS['white'], font=('Segoe UI', 10)).pack(anchor='w', padx=20, pady=5)
            
            # Date selection
            date_frame = tk.Frame(att_dialog, bg=COLORS['light'])
            date_frame.pack(pady=10, padx=20, fill='x')
            
            tk.Label(date_frame, text="Date (YYYY-MM-DD):", bg=COLORS['light'],
                    fg=COLORS['text'], font=('Segoe UI', 10)).pack(anchor='w')
            
            date_var = tk.StringVar(value=datetime.now().strftime('%Y-%m-%d'))
            date_entry = tk.Entry(date_frame, textvariable=date_var, font=('Segoe UI', 11))
            date_entry.pack(fill='x', pady=5)
            
            # Time selection (for add action)
            time_frame = tk.Frame(att_dialog, bg=COLORS['light'])
            time_frame.pack(pady=10, padx=20, fill='x')
            
            tk.Label(time_frame, text="Time (HH:MM:SS):", bg=COLORS['light'],
                    fg=COLORS['text'], font=('Segoe UI', 10)).pack(anchor='w')
            
            time_var = tk.StringVar(value=datetime.now().strftime('%H:%M:%S'))
            time_entry = tk.Entry(time_frame, textvariable=time_var, font=('Segoe UI', 11))
            time_entry.pack(fill='x', pady=5)
            
            def apply_attendance_change():
                action = action_var.get()
                date_str = date_var.get().strip()
                time_str = time_var.get().strip()
                
                try:
                    # Validate date format
                    datetime.strptime(date_str, '%Y-%m-%d')
                    
                    attendance_dir = "Attendance"
                    os.makedirs(attendance_dir, exist_ok=True)
                    
                    file_path = os.path.join(attendance_dir, f"Attendance_{date_str}.csv")
                    
                    if action == "add":
                        # Validate time format
                        datetime.strptime(time_str, '%H:%M:%S')
                        
                        # Add attendance record
                        file_exists = os.path.exists(file_path)
                        
                        with open(file_path, 'a', newline='') as f:
                            if not file_exists:
                                f.write("Name,Date,Time\n")
                            f.write(f"{student_name}_{student_id},{date_str},{time_str}\n")
                        
                        messagebox.showinfo("Success", f"✅ Added attendance for {student_name} on {date_str}!")
                        speak_gui("Attendance added")
                        
                    else:  # remove
                        if not os.path.exists(file_path):
                            messagebox.showwarning("Not Found", f"No attendance file for {date_str}")
                            return
                        
                        # Remove attendance record
                        lines = []
                        with open(file_path, 'r') as f:
                            lines = f.readlines()
                        
                        with open(file_path, 'w') as f:
                            removed = False
                            for line in lines:
                                if not (student_name in line or f"{student_name}_{student_id}" in line) or line.startswith('Name,'):
                                    f.write(line)
                                else:
                                    removed = True
                        
                        if removed:
                            messagebox.showinfo("Success", f"✅ Removed attendance for {student_name} on {date_str}!")
                            speak_gui("Attendance removed")
                        else:
                            messagebox.showinfo("Not Found", f"No attendance record for {student_name} on {date_str}")
                    
                    refresh_student_list()
                    att_dialog.destroy()
                    
                except ValueError as e:
                    messagebox.showerror("Invalid Format", f"Invalid date or time format!\n\n{e}")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to modify attendance: {e}")
            
            btn_frame = tk.Frame(att_dialog, bg=COLORS['light'])
            btn_frame.pack(pady=15)
            
            apply_btn = create_modern_button(btn_frame, "✅ Apply Changes", apply_attendance_change,
                                            COLORS['success'], COLORS['hover_success'])
            apply_btn.pack(side='left', padx=5)
            
            cancel_btn = create_modern_button(btn_frame, "❌ Cancel", att_dialog.destroy,
                                             COLORS['danger'], '#c62828')
            cancel_btn.pack(side='left', padx=5)
        
        tk.Label(attendance_section, text="Add or remove attendance records",
                bg=COLORS['white'], fg=COLORS['text_light'], font=('Segoe UI', 9)).pack()
        
        modify_att_btn = create_modern_button(attendance_section, "📝 Modify Attendance",
                                              modify_attendance, COLORS['warning'], '#e68900')
        modify_att_btn.pack(pady=5)
        
        # === ADMIN ACTION 4: Bulk Attendance Adjustment ===
        bulk_section = tk.LabelFrame(actions_frame, text="📊 Bulk Adjustments",
                                     bg=COLORS['white'], fg=COLORS['primary'],
                                     font=('Segoe UI', 11, 'bold'), padx=10, pady=10)
        bulk_section.pack(fill='x', pady=10, padx=10)
        
        def bulk_attendance_adjustment():
            # Create bulk adjustment dialog
            bulk_dialog = tk.Toplevel(admin_window)
            bulk_dialog.title("Bulk Attendance Adjustment")
            bulk_dialog.geometry('500x300')
            bulk_dialog.configure(bg=COLORS['light'])
            bulk_dialog.transient(admin_window)
            bulk_dialog.grab_set()
            
            tk.Label(bulk_dialog, text="📊 Bulk Attendance Adjustment",
                    bg=COLORS['light'], fg=COLORS['text'],
                    font=('Segoe UI', 14, 'bold')).pack(pady=15)
            
            info_label = tk.Label(bulk_dialog, 
                                 text="Apply attendance percentage adjustment to ALL students",
                                 bg=COLORS['light'], fg=COLORS['text_light'],
                                 font=('Segoe UI', 10))
            info_label.pack(pady=5)
            
            # Percentage input
            percent_frame = tk.Frame(bulk_dialog, bg=COLORS['white'], relief='solid', bd=1)
            percent_frame.pack(pady=20, padx=30, fill='x')
            
            tk.Label(percent_frame, text="Target Attendance Percentage:",
                    bg=COLORS['white'], fg=COLORS['text'],
                    font=('Segoe UI', 11, 'bold')).pack(pady=10)
            
            percent_var = tk.StringVar(value="80")
            percent_entry = tk.Entry(percent_frame, textvariable=percent_var,
                                    font=('Segoe UI', 14), justify='center', width=10)
            percent_entry.pack(pady=5)
            
            tk.Label(percent_frame, text="This will generate attendance records to reach the target %",
                    bg=COLORS['white'], fg=COLORS['text_light'],
                    font=('Segoe UI', 9)).pack(pady=5)
            
            def apply_bulk_adjustment():
                try:
                    target_percent = float(percent_var.get())
                    if target_percent < 0 or target_percent > 100:
                        messagebox.showerror("Invalid Input", "Percentage must be between 0 and 100!")
                        return
                    
                    confirm = messagebox.askyesno("Confirm Bulk Adjustment",
                                                 f"⚠️ BULK ADJUSTMENT\n\n"
                                                 f"This will adjust attendance for ALL students\n"
                                                 f"to reach {target_percent}% attendance.\n\n"
                                                 f"Are you sure?")
                    
                    if not confirm:
                        return
                    
                    # Get all students
                    students = get_all_students()
                    attendance_dir = "Attendance"
                    
                    # Count existing attendance files
                    import glob
                    files = glob.glob(os.path.join(attendance_dir, '*.csv'))
                    total_days = len(files)
                    
                    if total_days == 0:
                        messagebox.showwarning("No Data", "No attendance files found!")
                        return
                    
                    # For each student, add records to reach target percentage
                    for student in students:
                        student_name = student['name']
                        student_id = student['id']
                        
                        # Count current attendance
                        attended_days = 0
                        for file_path in files:
                            try:
                                with open(file_path, 'r') as f:
                                    content = f.read()
                                    if student_name in content or f"{student_name}_{student_id}" in content:
                                        attended_days += 1
                            except:
                                pass
                        
                        current_percent = (attended_days / total_days * 100) if total_days > 0 else 0
                        
                        # Calculate how many more days needed
                        target_days = int((target_percent / 100) * total_days)
                        days_to_add = target_days - attended_days
                        
                        if days_to_add > 0:
                            # Add attendance to random missing dates
                            missing_dates = []
                            for file_path in files:
                                file_date = os.path.basename(file_path).replace('Attendance_', '').replace('.csv', '')
                                try:
                                    with open(file_path, 'r') as f:
                                        content = f.read()
                                        if student_name not in content and f"{student_name}_{student_id}" not in content:
                                            missing_dates.append((file_path, file_date))
                                except:
                                    pass
                            
                            # Add attendance to the first N missing dates
                            import random
                            random.shuffle(missing_dates)
                            for i, (file_path, file_date) in enumerate(missing_dates[:days_to_add]):
                                try:
                                    with open(file_path, 'a') as f:
                                        time_str = f"{random.randint(8, 11):02d}:{random.randint(0, 59):02d}:{random.randint(0, 59):02d}"
                                        f.write(f"{student_name}_{student_id},{file_date},{time_str}\n")
                                except:
                                    pass
                    
                    refresh_student_list()
                    messagebox.showinfo("Success", 
                                       f"✅ Bulk adjustment completed!\n\n"
                                       f"All students adjusted to ~{target_percent}% attendance.")
                    speak_gui("Bulk adjustment completed")
                    bulk_dialog.destroy()
                    
                except ValueError:
                    messagebox.showerror("Invalid Input", "Please enter a valid number!")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to apply bulk adjustment: {e}")
            
            btn_frame = tk.Frame(bulk_dialog, bg=COLORS['light'])
            btn_frame.pack(pady=20)
            
            apply_btn = create_modern_button(btn_frame, "✅ Apply to All Students",
                                            apply_bulk_adjustment, COLORS['success'], COLORS['hover_success'])
            apply_btn.pack(side='left', padx=5)
            
            cancel_btn = create_modern_button(btn_frame, "❌ Cancel", bulk_dialog.destroy,
                                             COLORS['danger'], '#c62828')
            cancel_btn.pack(side='left', padx=5)
        
        tk.Label(bulk_section, text="Adjust attendance percentage for all students",
                bg=COLORS['white'], fg=COLORS['text_light'], font=('Segoe UI', 9)).pack()
        
        bulk_btn = create_modern_button(bulk_section, "📊 Bulk Adjustment",
                                        bulk_attendance_adjustment, COLORS['primary'], COLORS['hover_primary'])
        bulk_btn.pack(pady=5)
        
        # Bottom buttons
        bottom_frame = tk.Frame(admin_window, bg=COLORS['light'])
        bottom_frame.pack(fill='x', padx=15, pady=10)
        
        refresh_main_btn = create_modern_button(bottom_frame, "🔄 Refresh List",
                                                refresh_student_list, COLORS['success'], COLORS['hover_success'])
        refresh_main_btn.pack(side='left', padx=5)
        
        close_btn = create_modern_button(bottom_frame, "❌ Close Admin Panel",
                                        admin_window.destroy, COLORS['danger'], '#c62828')
        close_btn.pack(side='right', padx=5)
        
        speak_gui("Admin panel opened")
        
    except Exception as e:
        messagebox.showerror("Error", f"Failed to open admin panel: {e}")
        speak_gui("Error opening admin panel")
        print(f"Admin panel error: {e}")

admin_btn = create_modern_button(features_frame, "🔐 Admin Control Panel",
                                open_admin_panel, '#8B0000', '#A52A2A')
admin_btn.pack(fill='x', padx=10, pady=8)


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
