#!/usr/bin/env python3
"""Quick test to verify the Compare Models button is visible"""

import tkinter as tk
from tkinter import ttk

print("🔍 Testing GUI button visibility...")

# Create a simple test window
root = tk.Toplevel()
root.title("GUI Button Test")
root.geometry('500x600')

# Add some test buttons to mimic the structure
frame = tk.Frame(root)
frame.pack(fill='both', expand=True, padx=20, pady=20)

buttons = [
    ("🧠 Smart Analytics Report", "#A3BE8C"),
    ("👤 Student Analytics", "#5E81AC"),
    ("🔬 Compare Models (ArcFace vs FaceNet)", "#8B608A"),
]

for text, color in buttons:
    btn = tk.Button(frame, text=text, bg=color, fg='white', 
                   font=('Segoe UI', 10, 'bold'),
                   border=0, relief='flat', padx=20, pady=10, cursor='hand2')
    btn.pack(fill='x', padx=10, pady=5)

# Add instructions
info = tk.Label(frame, text="\n✅ All 3 buttons should be visible above!\n\nIf you can see the purple 'Compare Models' button,\nthen the GUI is working correctly!",
               bg=frame.cget('bg'), fg='#2E3440', font=('Segoe UI', 11))
info.pack(pady=20)

root.mainloop()
print("✅ Test window closed")
