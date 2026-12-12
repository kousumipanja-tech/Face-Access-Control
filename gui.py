
import tkinter as tk
from tkinter import messagebox, simpledialog
import subprocess
import sys
import os
import json
import csv
import re

root = tk.Tk()
root.title("Face Access Control System")
root.geometry("850x720")
root.configure(bg="#172033")

process = None
enrollment_process = None


# --------------------------------
# LOAD PARTICIPANTS
# --------------------------------

def get_participants():
    try:
        with open("models/labels.json", "r") as file:
            return list(json.load(file).values())
    except:
        return []


# --------------------------------
# COUNT TRAINING IMAGES
# --------------------------------

def get_total_images():
    total = 0

    for person in get_participants():
        folder = os.path.join("dataset", person)

        if os.path.exists(folder):
            total += len([
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

    return total


# --------------------------------
# REGISTER NEW PARTICIPANT
# --------------------------------

def register_participant():
    global enrollment_process

    if enrollment_process is not None and enrollment_process.poll() is None:
        messagebox.showwarning(
            "Registration",
            "An enrollment session is already running."
        )
        return

    participant_id = simpledialog.askstring(
        "New Participant",
        "Enter Participant ID (example: user_04):",
        parent=root
    )

    if participant_id is None:
        return

    participant_id = participant_id.strip()

    if not re.fullmatch(r"user_[0-9]+", participant_id):
        messagebox.showerror(
            "Invalid ID",
            "Please enter an ID like user_04."
        )
        return

    folder = os.path.join("dataset", participant_id)

    if os.path.exists(folder):
        messagebox.showerror(
            "Already Exists",
            "This participant ID already exists."
        )
        return

    try:
        enrollment_process = subprocess.Popen(
            [sys.executable, "enroll.py"],
            stdin=subprocess.PIPE
        )

        enrollment_process.stdin.write(
            (participant_id + "\n").encode()
        )
        enrollment_process.stdin.flush()
        enrollment_process.stdin.close()

        messagebox.showinfo(
            "Enrollment Started",
            "The webcam enrollment window will open.\n\n"
            "Press S to save face samples.\n"
            "Press Q to finish enrollment.\n\n"
            "After enrollment, click TRAIN MODEL."
        )

    except Exception as error:
        messagebox.showerror(
            "Error",
            str(error)
        )


# --------------------------------
# TRAIN MODEL
# --------------------------------

def train_model():
    global enrollment_process

    if enrollment_process is not None and enrollment_process.poll() is None:
        messagebox.showwarning(
            "Enrollment Running",
            "Finish enrollment by pressing Q before training."
        )
        return

    try:
        result = subprocess.run(
            [sys.executable, "train.py"],
            check=True
        )

        update_dashboard()

        messagebox.showinfo(
            "Training Complete",
            "Face recognition model trained successfully!"
        )

    except subprocess.CalledProcessError:
        messagebox.showerror(
            "Training Error",
            "Model training failed. Check the terminal."
        )


# --------------------------------
# START RECOGNITION
# --------------------------------

def start_recognition():
    global process

    if process is not None and process.poll() is None:
        messagebox.showinfo(
            "Information",
            "Recognition is already running."
        )
        return

    process = subprocess.Popen(
        [sys.executable, "main.py"]
    )

    status_label.config(
        text="● Recognition Running",
        fg="#4ade80"
    )


# --------------------------------
# STOP RECOGNITION
# --------------------------------

def stop_recognition():
    global process

    if process is not None and process.poll() is None:
        process.terminate()
        process.wait()

    status_label.config(
        text="● Recognition Stopped",
        fg="#f87171"
    )


# --------------------------------
# VIEW ACCESS LOG
# --------------------------------

def view_log():
    window = tk.Toplevel(root)
    window.title("Access Log")
    window.geometry("750x400")

    text_area = tk.Text(
        window,
        font=("Consolas", 10)
    )
    text_area.pack(fill="both", expand=True)

    if os.path.exists("access_log.csv"):
        with open("access_log.csv", "r", newline="") as file:
            reader = csv.reader(file)

            for row in reader:
                text_area.insert(
                    "end",
                    " | ".join(row) + "\n"
                )
    else:
        text_area.insert("end", "No access log found.")

    text_area.config(state="disabled")


# --------------------------------
# VIEW PARTICIPANTS
# --------------------------------

def show_participants():
    window = tk.Toplevel(root)
    window.title("Registered Participants")
    window.geometry("450x350")
    window.configure(bg="#172033")

    tk.Label(
        window,
        text="REGISTERED PARTICIPANTS",
        font=("Arial", 16, "bold"),
        bg="#172033",
        fg="white"
    ).pack(pady=15)

    participants = get_participants()

    if not participants:
        tk.Label(
            window,
            text="No participants registered.",
            bg="#172033",
            fg="white"
        ).pack()
        return

    for person in participants:
        folder = os.path.join("dataset", person)

        count = 0

        if os.path.exists(folder):
            count = len([
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

        tk.Label(
            window,
            text=f"{person} - Training Images: {count}",
            font=("Arial", 12),
            bg="#172033",
            fg="#4ade80"
        ).pack(pady=8)


# --------------------------------
# UPDATE DASHBOARD
# --------------------------------

def update_dashboard():
    participants = get_participants()

    participants_value.config(
        text=str(len(participants))
    )

    images_value.config(
        text=str(get_total_images())
    )


# --------------------------------
# DASHBOARD TITLE
# --------------------------------

tk.Label(
    root,
    text="FACE ACCESS CONTROL SYSTEM",
    font=("Arial", 23, "bold"),
    bg="#172033",
    fg="white"
).pack(pady=20)

tk.Label(
    root,
    text="Real-Time Face Detection and Recognition",
    font=("Arial", 12),
    bg="#172033",
    fg="#b8c5d6"
).pack(pady=5)


# --------------------------------
# DASHBOARD CARDS
# --------------------------------

stats_frame = tk.Frame(
    root,
    bg="#172033"
)
stats_frame.pack(pady=25)

card1 = tk.Frame(
    stats_frame,
    bg="#24344f",
    width=300,
    height=110
)
card1.grid(row=0, column=0, padx=12)
card1.pack_propagate(False)

participants_value = tk.Label(
    card1,
    text="0",
    font=("Arial", 30, "bold"),
    bg="#24344f",
    fg="#60a5fa"
)
participants_value.pack(pady=8)

tk.Label(
    card1,
    text="Registered Participants",
    font=("Arial", 12),
    bg="#24344f",
    fg="white"
).pack()


card2 = tk.Frame(
    stats_frame,
    bg="#24344f",
    width=300,
    height=110
)
card2.grid(row=0, column=1, padx=12)
card2.pack_propagate(False)

images_value = tk.Label(
    card2,
    text="0",
    font=("Arial", 30, "bold"),
    bg="#24344f",
    fg="#4ade80"
)
images_value.pack(pady=8)

tk.Label(
    card2,
    text="Total Training Images",
    font=("Arial", 12),
    bg="#24344f",
    fg="white"
).pack()


# --------------------------------
# STATUS
# --------------------------------

status_label = tk.Label(
    root,
    text="● System Ready",
    font=("Arial", 13, "bold"),
    bg="#172033",
    fg="#60a5fa"
)
status_label.pack(pady=12)


# --------------------------------
# RECOGNITION BUTTONS
# --------------------------------

button_frame = tk.Frame(
    root,
    bg="#172033"
)
button_frame.pack(pady=10)

tk.Button(
    button_frame,
    text="START RECOGNITION",
    font=("Arial", 11, "bold"),
    bg="#16a34a",
    fg="white",
    width=22,
    command=start_recognition
).grid(row=0, column=0, padx=10, pady=8)

tk.Button(
    button_frame,
    text="STOP RECOGNITION",
    font=("Arial", 11, "bold"),
    bg="#dc2626",
    fg="white",
    width=22,
    command=stop_recognition
).grid(row=0, column=1, padx=10, pady=8)


# --------------------------------
# OTHER BUTTONS
# --------------------------------

tk.Button(
    root,
    text="REGISTER NEW PARTICIPANT",
    font=("Arial", 11, "bold"),
    bg="#7c3aed",
    fg="white",
    width=30,
    command=register_participant
).pack(pady=7)

tk.Button(
    root,
    text="TRAIN MODEL",
    font=("Arial", 11, "bold"),
    bg="#0891b2",
    fg="white",
    width=30,
    command=train_model
).pack(pady=7)

tk.Button(
    root,
    text="VIEW ACCESS LOG",
    font=("Arial", 11, "bold"),
    bg="#2563eb",
    fg="white",
    width=30,
    command=view_log
).pack(pady=7)

tk.Button(
    root,
    text="VIEW PARTICIPANTS",
    font=("Arial", 11, "bold"),
    bg="#475569",
    fg="white",
    width=30,
    command=show_participants
).pack(pady=7)


# Initial dashboard values
update_dashboard()


# --------------------------------
# CLOSE APPLICATION
# --------------------------------

def on_close():
    global process, enrollment_process

    for running_process in (process, enrollment_process):
        if running_process is not None and running_process.poll() is None:
            running_process.terminate()
            running_process.wait()

    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)

root.mainloop()
