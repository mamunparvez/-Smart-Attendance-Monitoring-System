import cv2
import numpy as np
import os
import csv
import time
import pickle
from datetime import datetime
from sklearn.neighbors import KNeighborsClassifier
from tkinter import *
from tkinter import messagebox
from PIL import Image, ImageTk

# --- Setup ---
if not os.path.exists('data'):
    os.makedirs('data')
if not os.path.exists('Attendance'):
    os.makedirs('Attendance')

# Load or initialize models
facedetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
knn = None
names, faces = [], []
if os.path.exists('data/names.pkl') and os.path.exists('data/face_data.pkl'):
    with open('data/names.pkl', 'rb') as f:
        names = pickle.load(f)
    with open('data/face_data.pkl', 'rb') as f:
        faces = pickle.load(f)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(faces, names)

# --- GUI Setup ---
root = Tk()
root.title("Face Recognition Attendance System")
root.geometry("800x600")

video = cv2.VideoCapture(0)
frame_label = Label(root)
frame_label.pack()

status_label = Label(root, text="", fg="green", font=("Arial", 12))
status_label.pack(pady=5)

name_entry = Entry(root)
name_entry.pack(pady=5)
name_entry.insert(0, "Enter Name for Registration")

# State variables
mode = "recognition"  # or "registration"
face_data = []
logged_names = set()
current_name = None

# --- Helper Functions ---


def capture_frame():
    global face_data, logged_names, current_name

    ret, frame = video.read()
    if not ret:
        return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_rects = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_rects:
        face = frame[y:y+h, x:x+w]
        resized = cv2.resize(face, (50, 50)).flatten()

        if mode == "registration":
            if len(face_data) < 100:
                face_data.append(resized)
                cv2.putText(frame, f"Capturing {len(face_data)}/100",
                            (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            if len(face_data) == 100:
                save_registered_data()
        else:
            if knn:
                prediction = knn.predict([resized])[0]
                current_name = prediction
                cv2.putText(frame, prediction, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
    # Convert to Tkinter-compatible image
    img_tk = ImageTk.PhotoImage(image=Image.fromarray(img_rgb))
    frame_label.imgtk = img_tk
    frame_label.configure(image=img_tk)  # Update image on label

    root.after(10, capture_frame)  # Schedule next frame update


def save_registered_data():
    global face_data, knn, names, faces, current_name
    name = name_entry.get().strip()
    if not name:
        messagebox.showerror("Error", "Enter a valid name.")
        return
    face_data_np = np.array(face_data).reshape(100, -1)

    # Load existing if needed
    if os.path.exists('data/face_data.pkl'):
        with open('data/face_data.pkl', 'rb') as f:
            old_faces = pickle.load(f)
        with open('data/names.pkl', 'rb') as f:
            old_names = pickle.load(f)
        face_data_np = np.append(old_faces, face_data_np, axis=0)
        names = old_names + [name] * 100
    else:
        names = [name] * 100

    # Save
    with open('data/face_data.pkl', 'wb') as f:
        pickle.dump(face_data_np, f)
    with open('data/names.pkl', 'wb') as f:
        pickle.dump(names, f)

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(face_data_np, names)

    face_data.clear()
    messagebox.showinfo("Success", f"Face data registered for {name}.")
    set_mode("recognition")


def set_mode(new_mode):
    global mode, face_data, current_name
    mode = new_mode
    face_data = []
    current_name = None
    status_label.config(text=f"Mode: {mode.capitalize()}")

    if mode == "recognition":
        capture_frame()  # Start capturing the frame when in recognition mode


def mark_attendance():
    global current_name
    if not current_name:
        messagebox.showwarning(
            "Warning", "No face detected to mark attendance.")
        return
    ts = time.time()
    date = datetime.fromtimestamp(ts).strftime("%d-%m-%y")
    timestamp = datetime.fromtimestamp(ts).strftime("%I:%M:%S %p")
    file_path = f'Attendance/Attendance_{date}.csv'
    exist = os.path.isfile(file_path)

    if current_name in logged_names:
        messagebox.showinfo(
            "Already Marked", f"{current_name}'s attendance already marked.")
        return

    with open(file_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not exist:
            writer.writerow(['NAME', 'TIME'])
        writer.writerow([current_name, timestamp])

    logged_names.add(current_name)
    messagebox.showinfo(
        "Attendance", f"Attendance marked for {current_name} at {timestamp}.")


def on_quit():
    video.release()
    root.destroy()
    cv2.destroyAllWindows()


# --- Buttons ---
Button(root, text="Register Face",
       command=lambda: set_mode("registration")).pack(pady=5)
Button(root, text="Mark Attendance", command=mark_attendance).pack(pady=5)
Button(root, text="Quit", fg="red", command=on_quit).pack(pady=10)

# --- Start ---
set_mode("recognition")
root.mainloop()
