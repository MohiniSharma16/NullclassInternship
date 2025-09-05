#!/usr/bin/env python3
"""
Minimal GUI for testing basic Tkinter functionality.
"""

import tkinter as tk
from tkinter import ttk

def main():
    # Create root window
    root = tk.Tk()
    root.title("Minimal Test")
    root.geometry("400x300")
    
    # Force window to front
    root.lift()
    root.attributes('-topmost', True)
    root.attributes('-topmost', False)
    
    # Add content
    label = tk.Label(root, text="MINIMAL GUI TEST", font=("Arial", 20, "bold"), fg="red")
    label.pack(pady=50)
    
    button = tk.Button(root, text="CLICK ME!", font=("Arial", 16), bg="blue", fg="white")
    button.pack(pady=20)
    
    # Add a frame
    frame = tk.Frame(root, bg="yellow", height=100)
    frame.pack(fill='x', padx=20, pady=20)
    
    tk.Label(frame, text="This is a yellow frame", bg="yellow").pack(pady=20)
    
    print("Minimal GUI created. You should see a colorful window with text and buttons.")
    print("If you still see a blank white window, there's a fundamental Tkinter issue.")
    
    # Start the main loop
    root.mainloop()

if __name__ == "__main__":
    main()


