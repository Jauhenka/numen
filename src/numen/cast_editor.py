"""Private, local pregame editor. No browser, network listener or camera."""

import os
import sqlite3
from pathlib import Path

from pydantic import ValidationError

from .cast import CastProfile, Quest, import_photos
from .providers.vision import OpenCV, read_photo


def read_form(values):
    fields = {k: v.strip() for k, v in values.items()}
    question, answers, reward = (fields.pop(k) for k in ("question", "answers", "reward"))
    quest = None
    if question or answers or reward:
        quest = Quest(question=question, answers=answers.split("|"), reward=reward)
    return CastProfile(**(fields | {"greeting": fields["greeting"] or None}), quest=quest)


def prepare(store, session, folder):
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        raise RuntimeError("Install Python with Tk to use the pregame editor.") from None

    os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "32000000")
    try:
        model = OpenCV(folder, matching=True)
        root = tk.Tk()
    except ImportError:
        raise RuntimeError("Install the vision extra to process photos.") from None
    except tk.TclError:
        raise RuntimeError("Open the editor in a desktop session with Tk available.") from None
    root.title(f"Numen   ·   Oracle   /   {session}")
    frame = ttk.Frame(root, padding=(24, 18))
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    fields = {}
    selected = []
    permission = tk.BooleanVar()
    dialogue = tk.BooleanVar()
    status = tk.StringVar(value="Choose 1–8 JPEG or PNG photos of the same person, alone.")

    def choose():
        paths = filedialog.askopenfilenames(
            parent=root,
            title="Select solo portraits",
            filetypes=[("Portraits", ("*.jpg", "*.jpeg", "*.png"))],
        )
        if paths:
            selected[:] = [Path(p) for p in paths]
            status.set(f"{len(paths)} selected   ·   Originals stay in place.")
            permission.set(False)
            dialogue.set(False)

    def save():
        values = {k: v.get() for k, v in fields.items()}
        player = values.pop("player").strip()
        try:
            profile = read_form(values)
            expiry = import_photos(
                store,
                session,
                player,
                profile,
                selected,
                lambda path: read_photo(model, path),
                confirmed=permission.get(),
                dialogue=dialogue.get(),
            )
        except ValidationError as exc:
            error = exc.errors(include_input=False)[0]
            key = " / ".join(map(str, error["loc"]))
            messagebox.showerror("Check the character", f"{key} — {error['msg']}", parent=root)
            return
        except ValueError as exc:
            messagebox.showerror("Unable to add character", str(exc), parent=root)
            return
        except (OSError, sqlite3.Error):
            messagebox.showerror(
                "Unable to save", "Check local files and game permissions.", parent=root
            )
            return
        messagebox.showinfo(
            "Character saved",
            f"Keep the ID {player} for withdrawal. Permission ends by {expiry.date()} or at game end.",
            parent=root,
        )
        selected.clear()
        permission.set(False)
        dialogue.set(False)
        status.set("Choose photos for the next character.")
        for key, field in fields.items():
            field.set("neutral" if key == "relation" else "")

    def note(row, text, heading=False):
        opts = {"font": ("TkDefaultFont", 16, "bold")} if heading else {}
        ttk.Label(frame, text=text, **opts).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(8, 4)
        )

    def entry(row, key, label):
        var = fields[key] = tk.StringVar()
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18))
        if key == "relation":
            widget = ttk.Combobox(
                frame,
                textvariable=var,
                state="readonly",
                values=("neutral", "love", "hate", "fear"),
            )
            var.set("neutral")
        else:
            widget = ttk.Entry(frame, textvariable=var, width=48)
        widget.grid(row=row, column=1, sticky="ew", pady=3)

    note(0, "Add a character", True)
    note(
        1,
        "Use fictional, public details. The Oracle may speak these aloud. No photos are copied.",
    )
    ttk.Button(frame, text="Choose photos…", command=choose).grid(
        row=2, column=0, sticky="w", pady=6
    )
    ttk.Label(frame, textvariable=status).grid(row=2, column=1, sticky="w")
    entry(3, "player", "Unique ID  ·  e.g. moon-1")
    entry(4, "name", "Spoken game name")
    entry(5, "relation", "Oracle’s feeling")
    entry(6, "background", "Public backstory")
    entry(7, "greeting", "Greeting with {name}  ·  optional")
    note(8, "Riddle   /   optional", True)
    note(9, "Fill all three fields or leave them blank. Separate alternative answers with |.")
    entry(10, "question", "Offer and question")
    entry(11, "answers", "Accepted answers")
    entry(12, "reward", "Spoken reward")
    note(13, "Permission   /   this game only, up to one year", True)
    ttk.Checkbutton(
        frame,
        variable=permission,
        text="The player agreed to photo enrollment, local face matching, public greetings and quest progress.",
    ).grid(row=14, column=0, columnspan=2, sticky="w")
    ttk.Checkbutton(
        frame,
        variable=dialogue,
        text="The player also agreed to store dialogue locally and recall it aloud.",
    ).grid(row=15, column=0, columnspan=2, sticky="w")
    buttons = ttk.Frame(frame)
    buttons.grid(row=16, column=0, columnspan=2, sticky="e", pady=(14, 0))
    ttk.Button(buttons, text="Close", command=root.destroy).pack(side="left")
    ttk.Button(buttons, text="Save character", command=save, default="active").pack(side="left")
    root.mainloop()
