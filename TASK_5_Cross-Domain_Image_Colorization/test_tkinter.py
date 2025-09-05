#!/usr/bin/env python3
"""
Simple Tkinter test to diagnose display issues.
"""

import tkinter as tk
from tkinter import ttk

def main():
    # Create root window
    root = tk.Tk()
    root.title("Tkinter Test")
    root.geometry("400x300")
    
    # Add some content
    label = tk.Label(root, text="Hello World! Tkinter is working!", font=("Arial", 16))
    label.pack(pady=20)
    
    button = tk.Button(root, text="Click Me!", command=lambda: print("Button clicked!"))
    button.pack(pady=10)
    
    # Add a frame with some widgets
    frame = ttk.LabelFrame(root, text="Test Frame", padding=10)
    frame.pack(pady=10, padx=20, fill="x")
    
    ttk.Label(frame, text="This is a test frame").pack()
    ttk.Entry(frame).pack(pady=5)
    
    print("Tkinter test window created. You should see a window with content.")
    print("If you see a blank white window, there's a display issue.")
    
    # Start the main loop
    root.mainloop()

if __name__ == "__main__":
    main()


