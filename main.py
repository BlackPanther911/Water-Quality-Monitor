import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import csv
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import ai_model

CSV_FILE = "results.csv"
COLORS = {"Safe": "#2ecc71", "Moderate": "#f1c40f", "Unsafe": "#e74c3c"}


def save_result(ph, turb, temp, dox, label, score):
    file_exists = os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "pH", "Turbidity", "Temperature",
                             "Dissolved_Oxygen", "Result", "Score"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                         ph, turb, temp, dox, label, round(score, 2)])


def analyze():
    try:
        ph = float(entry_ph.get())
        turb = float(entry_turb.get())
        temp = float(entry_temp.get())
        dox = float(entry_do.get())
    except ValueError:
        messagebox.showerror("Error", "Please enter valid numbers in all fields.")
        return

    label, score, reasons = ai_model.rule_based_predict(ph, turb, temp, dox)
    ml_label = ai_model.ml_predict(ph, turb, temp, dox)

    result_label.config(text=f"Prediction: {label}", fg=COLORS[label])
    ml_label_widget.config(text=f"ML Model agrees: {ml_label}")

    explanation = "\n".join(f"• {r}" for r in reasons)
    explanation_box.config(state="normal")
    explanation_box.delete("1.0", tk.END)
    explanation_box.insert(tk.END, explanation)
    explanation_box.config(state="disabled")

    save_result(ph, turb, temp, dox, label, score)
    draw_chart(ph, turb, temp, dox)


def draw_chart(ph, turb, temp, dox):
    ax.clear()
    params = ["pH", "Turbidity", "Temp", "DO"]
    values = [ph, turb, temp, dox]
    safe = [7.5, 5, 25, 8]
    colors = ["#3498db", "#9b59b6", "#e67e22", "#1abc9c"]

    ax.bar(params, values, color=colors, alpha=0.8, label="Your Sample")
    ax.plot(params, safe, "ko--", label="Ideal Safe Value")
    ax.set_ylabel("Value")
    ax.set_title("Water Parameters vs Safe Levels")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    canvas.draw()


def show_history():
    if not os.path.exists(CSV_FILE):
        messagebox.showinfo("History", "No test results saved yet.")
        return

    win = tk.Toplevel(root)
    win.title("Test History")
    win.geometry("700x400")

    tree = ttk.Treeview(win, columns=("Time", "pH", "Turb", "Temp", "DO", "Result", "Score"),
                        show="headings")
    for col in tree["columns"]:
        tree.heading(col, text=col)
        tree.column(col, width=90, anchor="center")

    with open(CSV_FILE) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            tree.insert("", tk.END, values=row)

    tree.pack(fill="both", expand=True, padx=10, pady=10)


# Build GUI
root = tk.Tk()
root.title("💧 Water Quality Monitor")
root.geometry("900x650")
root.configure(bg="#ecf0f1")

tk.Label(root, text="Water Quality Monitor", font=("Segoe UI", 22, "bold"),
         bg="#ecf0f1", fg="#2c3e50").pack(pady=10)

input_frame = tk.Frame(root, bg="#ecf0f1")
input_frame.pack(pady=5)

labels = ["pH Level:", "Turbidity (NTU):", "Temperature (°C):", "Dissolved Oxygen (mg/L):"]
entries = []
for i, lbl in enumerate(labels):
    tk.Label(input_frame, text=lbl, bg="#ecf0f1", font=("Arial", 11)).grid(
        row=i, column=0, sticky="e", pady=4, padx=8)
    e = tk.Entry(input_frame, width=18, font=("Arial", 11))
    e.grid(row=i, column=1, pady=4)
    entries.append(e)

entry_ph, entry_turb, entry_temp, entry_do = entries

btn_frame = tk.Frame(root, bg="#ecf0f1")
btn_frame.pack(pady=8)
tk.Button(btn_frame, text="🔍 Analyze Water", command=analyze,
          bg="#3498db", fg="white", font=("Arial", 12, "bold"), width=18).grid(row=0, column=0, padx=6)
tk.Button(btn_frame, text="📜 View History", command=show_history,
          bg="#95a5a6", fg="white", font=("Arial", 12, "bold"), width=18).grid(row=0, column=1, padx=6)

result_label = tk.Label(root, text="Prediction: —", font=("Arial", 18, "bold"), bg="#ecf0f1")
result_label.pack(pady=6)

ml_label_widget = tk.Label(root, text="ML Model agrees: —", font=("Arial", 11, "italic"), bg="#ecf0f1")
ml_label_widget.pack()

tk.Label(root, text="Why this result?", font=("Arial", 12, "bold"), bg="#ecf0f1").pack()
explanation_box = tk.Text(root, height=4, width=80, font=("Arial", 10), state="disabled")
explanation_box.pack(pady=4)

fig, ax = plt.subplots(figsize=(6, 3))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=5)

root.mainloop()