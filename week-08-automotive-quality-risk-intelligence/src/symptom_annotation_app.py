"""
Automotive Quality Risk Intelligence
Local Blind Symptom Annotation Application

Application version: 1.0.1
Annotation protocol: 1.1.0

All complaint narratives and annotations remain local.
"""

import argparse
import hashlib
import os
import re
import tempfile
import tkinter as tk

from pathlib import Path
from tkinter import ttk, messagebox

import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

APP_VERSION = "1.0.1"
PROTOCOL_VERSION = "1.1.0"

ROOT = Path(__file__).resolve().parents[1]

LOCAL_DIR = (
    ROOT / "data" / "processed"
    / "symptom_validation_local"
)

REFERENCE_FILE = (
    ROOT / "docs"
    / "symptom_annotation_reference.csv"
)

GUIDELINES_FILE = (
    ROOT / "docs"
    / "symptom_annotation_guidelines.md"
)

SYMPTOM_IDS = [
    f"SYM{i:03d}" for i in range(1, 21)
]

CONTEXT_CODES = ("A", "N", "U", "H", "M", "R")

LABEL_NAMES = {
    "A": "Affirmed",
    "N": "Negated",
    "U": "Uncertain",
    "H": "Hypothetical",
    "M": "Ambiguous",
    "R": "Review required",
    "X": "Not supported / not mentioned",
}

SAMPLE_SIZES = {
    "DEVELOPMENT": 100,
    "VALIDATION": 100,
    "HOLDOUT": 200,
}

REQUIRED_COLUMNS = [
    "annotation_id",
    "masked_text",
    "annotation_status",
    "annotator_id",
    *SYMPTOM_IDS,
    "annotation_notes",
    "review_required",
]


# ==========================================================
# VALIDATION UTILITIES
# ==========================================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def valid_label(value):

    if value in ("", "X", "R"):
        return True

    parts = value.split(";")

    canonical = [
        code
        for code in CONTEXT_CODES[:-1]
        if code in parts
    ]

    return parts == canonical and bool(parts)


def encode_labels(selected):

    if any(
        code not in CONTEXT_CODES
        for code in selected
    ):
        raise ValueError("Unknown context label.")

    if not selected:
        return "X"

    if "R" in selected:

        if len(selected) > 1:
            raise ValueError(
                "R cannot be combined with other labels."
            )

        return "R"

    return ";".join(
        code
        for code in CONTEXT_CODES[:-1]
        if code in selected
    )


def load_reference():

    reference = pd.read_csv(
        REFERENCE_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    if reference["symptom_id"].tolist() != SYMPTOM_IDS:
        raise ValueError(
            "Unexpected symptom reference IDs."
        )

    return dict(
        zip(
            reference["symptom_id"],
            reference["symptom_name"],
        )
    )


def load_guidelines():

    text = GUIDELINES_FILE.read_text(
        encoding="utf-8-sig"
    )

    if (
        f"Annotation protocol version: {PROTOCOL_VERSION}"
        not in text
    ):
        raise ValueError(
            "Incorrect annotation protocol version."
        )

    pattern = re.compile(
        r"^###\s+(SYM\d{3})[^\n]*\n"
        r"(.*?)(?=^#{1,3}\s|\Z)",
        re.MULTILINE | re.DOTALL,
    )

    matches = pattern.findall(text)

    if [item[0] for item in matches] != SYMPTOM_IDS:
        raise ValueError(
            "Annotation definitions are incomplete."
        )

    return text, {
        symptom_id: definition.strip()
        for symptom_id, definition in matches
    }


def load_annotations(path, split):

    data = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    if data.columns.tolist() != REQUIRED_COLUMNS:
        raise ValueError(
            "Unexpected annotation file structure."
        )

    if len(data) != SAMPLE_SIZES[split]:
        raise ValueError(
            "Unexpected annotation sample size."
        )

    if not data["annotation_id"].is_unique:
        raise ValueError(
            "Duplicate annotation IDs detected."
        )

    if data["annotation_id"].str.strip().eq("").any():
        raise ValueError(
            "Empty annotation IDs detected."
        )

    for column in SYMPTOM_IDS:

        if not data[column].map(valid_label).all():
            raise ValueError(
                f"Invalid labels in {column}."
            )

    for _, row in data.iterrows():

        labels = row[SYMPTOM_IDS].tolist()
        status = row["annotation_status"]

        if status not in (
            "PENDING",
            "COMPLETED",
            "REVIEW_REQUIRED",
        ):
            raise ValueError(
                "Invalid annotation status."
            )

        if status == "COMPLETED":

            if "" in labels or "R" in labels:
                raise ValueError(
                    "Incomplete completed annotation."
                )

            if not row["annotator_id"].strip():
                raise ValueError(
                    "Missing annotator ID."
                )

            if row["review_required"] != "NO":
                raise ValueError(
                    "Inconsistent review status."
                )

        if status == "REVIEW_REQUIRED":

            if "R" not in labels or "" in labels:
                raise ValueError(
                    "Invalid review-required annotation."
                )

            if row["review_required"] != "YES":
                raise ValueError(
                    "Inconsistent review flag."
                )

            if not row["annotation_notes"].strip():
                raise ValueError(
                    "Missing review notes."
                )

            if not row["annotator_id"].strip():
                raise ValueError(
                    "Missing annotator ID."
                )

    return data


def atomic_save(data, path):

    descriptor, temporary_name = tempfile.mkstemp(
        prefix="annotation_",
        suffix=".tmp",
        dir=path.parent,
    )

    os.close(descriptor)

    temporary = Path(temporary_name)

    try:

        data.to_csv(
            temporary,
            index=False,
            encoding="utf-8-sig",
        )

        os.replace(temporary, path)

    finally:

        if temporary.exists():
            temporary.unlink()


# ==========================================================
# ANNOTATION APPLICATION
# ==========================================================

class AnnotationApp:

    def __init__(self, window, split):

        self.window = window
        self.split = split

        self.path = (
            LOCAL_DIR
            / f"{split.lower()}_annotation.csv"
        )

        self.data = load_annotations(
            self.path,
            split,
        )

        self.saved_hash = file_hash(self.path)

        self.reference = load_reference()

        (
            self.guidelines,
            self.definitions,
        ) = load_guidelines()

        unfinished = self.data.index[
            self.data["annotation_status"]
            != "COMPLETED"
        ].tolist()

        self.index = (
            unfinished[0] if unfinished else 0
        )

        self.variables = {}
        self.loading = False
        self.dirty = False

        self.annotator = tk.StringVar(
            value="ANNOTATOR_01"
        )

        self.reviewed = tk.BooleanVar(
            value=False
        )

        self.window.title(
            "Automotive Quality Risk Intelligence"
            " - Symptom Annotation"
        )

        screen_width = (
            self.window.winfo_screenwidth()
        )

        screen_height = (
            self.window.winfo_screenheight()
        )

        width = min(1150, screen_width - 60)
        height = min(750, screen_height - 100)

        self.window.geometry(
            f"{width}x{height}+10+10"
        )

        self.window.minsize(
            min(800, width),
            min(550, height),
        )

        self.window.protocol(
            "WM_DELETE_WINDOW",
            self.close_application,
        )

        self.build_interface()
        self.load_record()

        if os.name == "nt":

            try:
                self.window.state("zoomed")
            except tk.TclError:
                pass

        self.window.bind(
            "<Control-s>",
            self.keyboard_save,
        )


    # ======================================================
    # MAIN INTERFACE
    # ======================================================

    def build_interface(self):

        style = ttk.Style()

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 15, "bold"),
        )

        style.configure(
            "Heading.TLabel",
            font=("Segoe UI", 10, "bold"),
        )

        style.configure(
            "Save.TButton",
            font=("Segoe UI", 10, "bold"),
        )

        container = ttk.Frame(
            self.window,
            padding=8,
        )

        container.pack(
            fill="both",
            expand=True,
        )

        container.columnconfigure(
            0,
            weight=1,
        )

        # Only the symptom table expands vertically.
        container.rowconfigure(
            5,
            weight=1,
        )

        # --------------------------------------------------
        # HEADER
        # --------------------------------------------------

        header = ttk.Frame(container)

        header.grid(
            row=0,
            column=0,
            sticky="ew",
        )

        ttk.Label(
            header,
            text="Automotive Symptom Annotation",
            style="Title.TLabel",
        ).pack(side="left")

        ttk.Button(
            header,
            text="Full Guidelines",
            command=self.show_guidelines,
        ).pack(side="right")

        ttk.Label(
            container,
            text=(
                f"Split: {self.split} | "
                f"Protocol: {PROTOCOL_VERSION} | "
                f"Application: {APP_VERSION}"
            ),
        ).grid(
            row=1,
            column=0,
            sticky="w",
            pady=(2, 4),
        )

        # --------------------------------------------------
        # PROGRESS AND RECORD DETAILS
        # --------------------------------------------------

        progress_frame = ttk.Frame(container)

        progress_frame.grid(
            row=2,
            column=0,
            sticky="ew",
        )

        progress_frame.columnconfigure(
            0,
            weight=1,
        )

        self.progress_label = ttk.Label(
            progress_frame,
            style="Heading.TLabel",
        )

        self.progress_label.grid(
            row=0,
            column=0,
            sticky="w",
        )

        self.progress_bar = ttk.Progressbar(
            progress_frame,
            maximum=len(self.data),
        )

        self.progress_bar.grid(
            row=1,
            column=0,
            columnspan=3,
            sticky="ew",
            pady=(3, 5),
        )

        self.record_label = ttk.Label(
            progress_frame,
            style="Heading.TLabel",
        )

        self.record_label.grid(
            row=2,
            column=0,
            sticky="w",
        )

        ttk.Label(
            progress_frame,
            text="Annotator ID:",
        ).grid(
            row=2,
            column=1,
            padx=(5, 4),
        )

        ttk.Entry(
            progress_frame,
            textvariable=self.annotator,
            width=18,
        ).grid(
            row=2,
            column=2,
            sticky="e",
        )

        self.annotator.trace_add(
            "write",
            self.mark_dirty,
        )

        # --------------------------------------------------
        # COMPACT NARRATIVE
        # --------------------------------------------------

        narrative_frame = ttk.LabelFrame(
            container,
            text="Complaint Narrative",
            padding=4,
        )

        narrative_frame.grid(
            row=3,
            column=0,
            sticky="ew",
            pady=(5, 3),
        )

        self.narrative = tk.Text(
            narrative_frame,
            height=4,
            wrap="word",
            font=("Segoe UI", 10),
            padx=5,
            pady=4,
        )

        narrative_scroll = ttk.Scrollbar(
            narrative_frame,
            command=self.narrative.yview,
        )

        self.narrative.configure(
            yscrollcommand=narrative_scroll.set
        )

        narrative_scroll.pack(
            side="right",
            fill="y",
        )

        self.narrative.pack(
            side="left",
            fill="both",
            expand=True,
        )

        ttk.Label(
            container,
            text=(
                "A: Affirmed   |   N: Negated   |   "
                "U: Uncertain   |   H: Hypothetical   |   "
                "M: Ambiguous   |   R: Review required"
            ),
            wraplength=850,
        ).grid(
            row=4,
            column=0,
            sticky="w",
            pady=4,
        )

        # --------------------------------------------------
        # SCROLLABLE SYMPTOM TABLE
        # --------------------------------------------------

        self.build_symptom_table(
            container
        )

        # --------------------------------------------------
        # FIXED BOTTOM PANEL
        # --------------------------------------------------

        self.build_bottom_panel(
            container
        )


    # ======================================================
    # SYMPTOM TABLE
    # ======================================================

    def configure_table_columns(self, frame):

        frame.columnconfigure(
            0,
            weight=1,
            minsize=280,
        )

        for column in range(1, 7):

            frame.columnconfigure(
                column,
                minsize=42,
            )

        frame.columnconfigure(
            7,
            minsize=90,
        )


    def build_symptom_table(self, container):

        symptom_frame = ttk.LabelFrame(
            container,
            text="Symptom Categories",
            padding=3,
        )

        symptom_frame.grid(
            row=5,
            column=0,
            sticky="nsew",
        )

        symptom_frame.columnconfigure(
            0,
            weight=1,
        )

        symptom_frame.rowconfigure(
            1,
            weight=1,
        )

        # Fixed table headings.
        heading = ttk.Frame(symptom_frame)

        heading.grid(
            row=0,
            column=0,
            sticky="ew",
        )

        self.configure_table_columns(
            heading
        )

        ttk.Label(
            heading,
            text="Symptom",
            style="Heading.TLabel",
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=6,
            pady=3,
        )

        for column, code in enumerate(
            CONTEXT_CODES,
            start=1,
        ):

            ttk.Label(
                heading,
                text=code,
                style="Heading.TLabel",
            ).grid(
                row=0,
                column=column,
            )

        ttk.Label(
            heading,
            text="Guidance",
            style="Heading.TLabel",
        ).grid(
            row=0,
            column=7,
        )

        self.canvas = tk.Canvas(
            symptom_frame,
            highlightthickness=0,
            height=100,
        )

        self.canvas.grid(
            row=1,
            column=0,
            sticky="nsew",
        )

        scrollbar = ttk.Scrollbar(
            symptom_frame,
            orient="vertical",
            command=self.canvas.yview,
        )

        scrollbar.grid(
            row=1,
            column=1,
            sticky="ns",
        )

        self.canvas.configure(
            yscrollcommand=scrollbar.set
        )

        table = ttk.Frame(self.canvas)

        self.configure_table_columns(
            table
        )

        table_window = (
            self.canvas.create_window(
                (0, 0),
                window=table,
                anchor="nw",
            )
        )

        table.bind(
            "<Configure>",
            lambda event:
            self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            ),
        )

        self.canvas.bind(
            "<Configure>",
            lambda event:
            self.canvas.itemconfigure(
                table_window,
                width=event.width,
            ),
        )

        for row, symptom_id in enumerate(
            SYMPTOM_IDS
        ):

            ttk.Label(
                table,
                text=(
                    f"{symptom_id} - "
                    f"{self.reference[symptom_id]}"
                ),
            ).grid(
                row=row,
                column=0,
                sticky="w",
                padx=6,
                pady=2,
            )

            self.variables[symptom_id] = {}

            for column, code in enumerate(
                CONTEXT_CODES,
                start=1,
            ):

                variable = tk.BooleanVar(
                    value=False
                )

                self.variables[symptom_id][code] = (
                    variable
                )

                ttk.Checkbutton(
                    table,
                    variable=variable,
                    command=lambda sid=symptom_id,
                    c=code:
                    self.context_changed(sid, c),
                ).grid(
                    row=row,
                    column=column,
                    pady=2,
                )

            ttk.Button(
                table,
                text="Definition",
                command=lambda sid=symptom_id:
                self.show_definition(sid),
            ).grid(
                row=row,
                column=7,
                padx=3,
                pady=2,
            )

        self.bind_mousewheel(table)

        self.canvas.bind(
            "<MouseWheel>",
            self.scroll_table,
        )


    def bind_mousewheel(self, widget):

        widget.bind(
            "<MouseWheel>",
            self.scroll_table,
            add="+",
        )

        widget.bind(
            "<Button-4>",
            self.scroll_table,
            add="+",
        )

        widget.bind(
            "<Button-5>",
            self.scroll_table,
            add="+",
        )

        for child in widget.winfo_children():
            self.bind_mousewheel(child)


    def scroll_table(self, event):

        if getattr(event, "num", None) == 4:
            direction = -1

        elif getattr(event, "num", None) == 5:
            direction = 1

        elif event.delta > 0:
            direction = -1

        else:
            direction = 1

        self.canvas.yview_scroll(
            direction * 3,
            "units",
        )

        return "break"


    # ======================================================
    # FIXED BOTTOM CONTROLS
    # ======================================================

    def build_bottom_panel(self, container):

        bottom = ttk.Frame(container)

        bottom.grid(
            row=6,
            column=0,
            sticky="ew",
            pady=(4, 0),
        )

        notes_frame = ttk.LabelFrame(
            bottom,
            text="Annotation Notes",
            padding=3,
        )

        notes_frame.pack(fill="x")

        self.notes = tk.Text(
            notes_frame,
            height=2,
            wrap="word",
            font=("Segoe UI", 10),
        )

        notes_scroll = ttk.Scrollbar(
            notes_frame,
            command=self.notes.yview,
        )

        self.notes.configure(
            yscrollcommand=notes_scroll.set
        )

        notes_scroll.pack(
            side="right",
            fill="y",
        )

        self.notes.pack(
            side="left",
            fill="both",
            expand=True,
        )

        self.notes.bind(
            "<<Modified>>",
            self.notes_modified,
        )

        ttk.Checkbutton(
            bottom,
            text=(
                "I reviewed the complete narrative and "
                "all 20 categories. Unselected categories "
                "may be assigned X."
            ),
            variable=self.reviewed,
            command=self.mark_dirty,
        ).pack(
            anchor="w",
            pady=4,
        )

        navigation = ttk.Frame(bottom)

        navigation.pack(
            fill="x",
            pady=2,
        )

        ttk.Button(
            navigation,
            text="Previous",
            command=lambda:
            self.navigate(-1),
        ).pack(side="left", padx=2)

        ttk.Button(
            navigation,
            text="Skip / Next",
            command=lambda:
            self.navigate(1),
        ).pack(side="left", padx=2)

        ttk.Button(
            navigation,
            text="Next Unfinished",
            command=self.next_unfinished,
        ).pack(side="left", padx=2)

        ttk.Button(
            navigation,
            text="Clear",
            command=self.clear_selections,
        ).pack(side="left", padx=2)

        ttk.Button(
            navigation,
            text="Save and Next",
            style="Save.TButton",
            command=self.save_and_next,
        ).pack(side="right", padx=2)

        ttk.Button(
            navigation,
            text="Save",
            command=self.save_record,
        ).pack(side="right", padx=2)

        self.status_label = ttk.Label(
            bottom,
            text="Ready",
        )

        self.status_label.pack(
            anchor="w",
            pady=(3, 0),
        )


    # ======================================================
    # RECORD MANAGEMENT
    # ======================================================

    def mark_dirty(self, *args):

        if not self.loading:

            self.dirty = True

            if hasattr(self, "status_label"):

                self.status_label.configure(
                    text="Unsaved changes."
                )


    def notes_modified(self, event=None):

        if self.notes.edit_modified():

            self.mark_dirty()
            self.notes.edit_modified(False)


    def context_changed(self, symptom_id, code):

        variables = self.variables[symptom_id]

        if code == "R" and variables["R"].get():

            for other in CONTEXT_CODES[:-1]:
                variables[other].set(False)

        elif code != "R" and variables[code].get():

            variables["R"].set(False)

        self.reviewed.set(False)
        self.mark_dirty()


    def load_record(self):

        self.loading = True

        row = self.data.iloc[self.index]

        self.record_label.configure(
            text=(
                f"Complaint {self.index + 1}"
                f" of {len(self.data)} | "
                f"{row['annotation_id']} | "
                f"{row['annotation_status']}"
            )
        )

        self.narrative.configure(
            state="normal"
        )

        self.narrative.delete(
            "1.0",
            "end",
        )

        self.narrative.insert(
            "1.0",
            row["masked_text"],
        )

        self.narrative.configure(
            state="disabled"
        )

        self.narrative.yview_moveto(0)

        for symptom_id in SYMPTOM_IDS:

            labels = row[symptom_id].split(";")

            for code, variable in (
                self.variables[symptom_id].items()
            ):

                variable.set(
                    code in labels
                )

        self.notes.delete(
            "1.0",
            "end",
        )

        self.notes.insert(
            "1.0",
            row["annotation_notes"],
        )

        self.notes.edit_modified(False)

        if row["annotator_id"]:

            self.annotator.set(
                row["annotator_id"]
            )

        self.reviewed.set(False)

        self.canvas.yview_moveto(0)

        self.update_progress()

        self.status_label.configure(
            text="Record loaded."
        )

        self.loading = False
        self.dirty = False


    def update_progress(self):

        counts = self.data[
            "annotation_status"
        ].value_counts()

        completed = int(
            counts.get("COMPLETED", 0)
        )

        pending = int(
            counts.get("PENDING", 0)
        )

        review = int(
            counts.get("REVIEW_REQUIRED", 0)
        )

        percentage = (
            completed / len(self.data) * 100
        )

        self.progress_bar["value"] = completed

        self.progress_label.configure(
            text=(
                f"Completed: {completed} | "
                f"Pending: {pending} | "
                f"Review: {review} | "
                f"Progress: {percentage:.1f}%"
            )
        )


    # ======================================================
    # SAVING
    # ======================================================

    def save_record(self):

        if not self.reviewed.get():

            messagebox.showwarning(
                "Review confirmation required",
                "Review the full narrative and all "
                "20 categories, then tick the "
                "confirmation checkbox.",
            )

            return False

        annotator = self.annotator.get().strip()

        if not annotator:

            messagebox.showwarning(
                "Annotator ID required",
                "Enter an anonymized annotator ID.",
            )

            return False

        notes = self.notes.get(
            "1.0",
            "end-1c",
        ).strip()

        labels = {}

        try:

            for symptom_id in SYMPTOM_IDS:

                selected = [
                    code
                    for code, variable in
                    self.variables[symptom_id].items()
                    if variable.get()
                ]

                labels[symptom_id] = (
                    encode_labels(selected)
                )

        except ValueError as error:

            messagebox.showerror(
                "Invalid labels",
                str(error),
            )

            return False

        needs_review = (
            "R" in labels.values()
        )

        if needs_review and not notes:

            messagebox.showwarning(
                "Review notes required",
                "Explain why further review is needed.",
            )

            return False

        updated = self.data.copy()

        for symptom_id, value in labels.items():

            updated.at[
                self.index,
                symptom_id,
            ] = value

        updated.at[
            self.index,
            "annotator_id",
        ] = annotator

        updated.at[
            self.index,
            "annotation_notes",
        ] = notes

        updated.at[
            self.index,
            "review_required",
        ] = "YES" if needs_review else "NO"

        updated.at[
            self.index,
            "annotation_status",
        ] = (
            "REVIEW_REQUIRED"
            if needs_review
            else "COMPLETED"
        )

        try:

            if file_hash(self.path) != self.saved_hash:

                raise RuntimeError(
                    "The annotation file changed outside "
                    "this application. Close other editors "
                    "and restart the application before "
                    "saving again."
                )

            atomic_save(
                updated,
                self.path,
            )

            self.saved_hash = file_hash(
                self.path
            )

        except Exception as error:

            messagebox.showerror(
                "Save failed",
                str(error),
            )

            return False

        self.data = updated
        self.dirty = False

        self.update_progress()

        row = self.data.iloc[self.index]

        self.record_label.configure(
            text=(
                f"Complaint {self.index + 1}"
                f" of {len(self.data)} | "
                f"{row['annotation_id']} | "
                f"{row['annotation_status']}"
            )
        )

        self.status_label.configure(
            text="Annotation saved successfully."
        )

        return True


    def keyboard_save(self, event=None):

        self.save_record()
        return "break"


    def save_and_next(self):

        if not self.save_record():
            return

        if self.index < len(self.data) - 1:

            self.index += 1
            self.load_record()

        else:

            messagebox.showinfo(
                "End of sample",
                "Last complaint saved. "
                "Check the remaining progress.",
            )


    # ======================================================
    # NAVIGATION
    # ======================================================

    def confirm_navigation(self):

        if not self.dirty:
            return True

        answer = messagebox.askyesnocancel(
            "Unsaved changes",
            "Save the current annotation before "
            "continuing?\n\n"
            "Yes: Save changes\n"
            "No: Discard unsaved changes\n"
            "Cancel: Stay on this complaint",
        )

        if answer is None:
            return False

        if answer:
            return self.save_record()

        return True


    def navigate(self, direction):

        target = self.index + direction

        if not 0 <= target < len(self.data):
            return

        if self.confirm_navigation():

            self.index = target
            self.load_record()


    def next_unfinished(self):

        if not self.confirm_navigation():
            return

        unfinished = self.data.index[
            self.data["annotation_status"]
            != "COMPLETED"
        ].tolist()

        if not unfinished:

            messagebox.showinfo(
                "Completed",
                "All complaints are annotated.",
            )

            return

        later = [
            index
            for index in unfinished
            if index > self.index
        ]

        self.index = (
            later[0] if later else unfinished[0]
        )

        self.load_record()


    def clear_selections(self):

        confirmed = messagebox.askyesno(
            "Clear selections",
            "Clear all symptom selections for "
            "the current complaint?",
        )

        if not confirmed:
            return

        for variables in self.variables.values():

            for variable in variables.values():
                variable.set(False)

        self.reviewed.set(False)
        self.mark_dirty()


    # ======================================================
    # GUIDANCE WINDOWS
    # ======================================================

    def show_text_window(self, title, content):

        popup = tk.Toplevel(self.window)

        popup.title(title)

        width = min(
            800,
            self.window.winfo_screenwidth() - 80,
        )

        height = min(
            600,
            self.window.winfo_screenheight() - 120,
        )

        popup.geometry(
            f"{width}x{height}+30+30"
        )

        frame = ttk.Frame(
            popup,
            padding=8,
        )

        frame.pack(
            fill="both",
            expand=True,
        )

        ttk.Button(
            frame,
            text="Close",
            command=popup.destroy,
        ).pack(
            side="bottom",
            pady=5,
        )

        text = tk.Text(
            frame,
            wrap="word",
            font=("Segoe UI", 11),
            padx=8,
            pady=8,
        )

        scrollbar = ttk.Scrollbar(
            frame,
            command=text.yview,
        )

        text.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(
            side="right",
            fill="y",
        )

        text.pack(
            side="left",
            fill="both",
            expand=True,
        )

        text.insert(
            "1.0",
            content,
        )

        text.configure(
            state="disabled"
        )


    def show_definition(self, symptom_id):

        title = (
            f"{symptom_id} - "
            f"{self.reference[symptom_id]}"
        )

        self.show_text_window(
            title,
            self.definitions[symptom_id],
        )


    def show_guidelines(self):

        self.show_text_window(
            "Annotation Guidelines",
            self.guidelines,
        )


    def close_application(self):

        if self.confirm_navigation():
            self.window.destroy()


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Local blind symptom annotation tool."
        )
    )

    parser.add_argument(
        "--split",
        choices=list(SAMPLE_SIZES),
        default="DEVELOPMENT",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("AUTOMOTIVE SYMPTOM ANNOTATION APPLICATION")
    print("=" * 65)
    print(f"Application version: {APP_VERSION}")
    print(f"Annotation protocol: {PROTOCOL_VERSION}")
    print(f"Requested split: {args.split}")
    print("Mode: Blind manual annotation")
    print("Predictions: Not loaded")
    print("Network access: Not required")

    window = tk.Tk()

    try:

        app = AnnotationApp(
            window,
            args.split,
        )

    except Exception as error:

        messagebox.showerror(
            "Application startup failed",
            str(error),
        )

        window.destroy()
        raise

    print(f"Loaded complaints: {len(app.data)}")
    print(f"Symptom categories: {len(app.reference)}")
    print(f"Category definitions: {len(app.definitions)}")
    print("Application initialized successfully.")

    window.mainloop()


if __name__ == "__main__":
    main()