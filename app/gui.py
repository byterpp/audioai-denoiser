"""Interfejs graficzny AudioAI Denoiser (CustomTkinter, Dark Mode).

Jeden tor: fizyczny mikrofon (albo dwa, zmiksowane automikserem) →
odszumianie → kabel wirtualny → Discord.

Zasada nadrzędna: wątek GUI nigdy nie liczy audio. Operacje potencjalnie
wolne (otwieranie strumieni, ładowanie wag, zmiana backendu) uruchamiane są
w wątkach tła, a wynik wraca do GUI przez self.after(...).
"""
import os
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk

from app import audio_engine
from app.audio_engine import AudioEngine
from app.inference import DenoiserEngine, available_backends
from app.paths import default_weights_path

ACCENT = "#2FA572"
ACCENT_HOVER = "#106A43"
DANGER = "#B83B3B"
DANGER_HOVER = "#8A2B2B"
CARD_BG = ("#242424", "#1D1E1E")
FIELD_BG = "#2B2B2B"
MUTED = "#9A9A9A"

# Wielokrotności ramki sieci (160 próbek = 10 ms) — inaczej reszta paczki czeka
# na następną i opóźnienie skacze o jedną ramkę.
CHUNK_OPTIONS = [160, 320, 480, 960, 1920]
NO_DEVICE = "— wybierz urządzenie —"
NO_SECOND = "— brak (jeden mikrofon) —"
PIPELINE = "mic"


def _menu(master, values):
    return ctk.CTkOptionMenu(master, values=values, fg_color=FIELD_BG, button_color="#3A3A3A",
                             button_hover_color="#4A4A4A", dynamic_resizing=False)


def _hint(master, text, **grid):
    label = ctk.CTkLabel(master, text=text, font=ctk.CTkFont(size=11), text_color=MUTED, anchor="w")
    label.grid(sticky="ew", **grid)
    return label


class MicCard(ctk.CTkFrame):
    """Mikrofon → kabel wirtualny: wybór urządzeń, przełącznik AI, mierniki."""

    def __init__(self, master, on_toggle):
        super().__init__(master, corner_radius=12, fg_color=CARD_BG)
        self.on_toggle = on_toggle
        self.grid_columnconfigure((0, 1), weight=1, uniform="io")

        ctk.CTkLabel(self, text="Mikrofon → Discord", font=ctk.CTkFont(size=15, weight="bold"),
                     anchor="w").grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 0))
        self.ai_switch = ctk.CTkSwitch(self, text="Odszumianie AI", progress_color=ACCENT,
                                       font=ctk.CTkFont(size=13), command=self._toggled)
        self.ai_switch.select()
        self.ai_switch.grid(row=0, column=1, sticky="e", padx=16, pady=(14, 0))
        _hint(self, "W Discordzie: Ustawienia → Głos i wideo → Urządzenie wejściowe = CABLE Output.",
              row=1, column=0, columnspan=2, padx=16)

        _hint(self, "Wejście — Twój fizyczny mikrofon", row=2, column=0, padx=(16, 8), pady=(12, 0))
        _hint(self, "Wyjście — CABLE Input (kabel wirtualny)", row=2, column=1, padx=(8, 16), pady=(12, 0))
        self.input_menu = _menu(self, [NO_DEVICE])
        self.input_menu.grid(row=3, column=0, sticky="ew", padx=(16, 8), pady=(2, 0))
        self.output_menu = _menu(self, [NO_DEVICE])
        self.output_menu.grid(row=3, column=1, sticky="ew", padx=(8, 16), pady=(2, 0))

        _hint(self, "Wejście 2 — drugi mikrofon (opcjonalnie)", row=4, column=0,
              padx=(16, 8), pady=(12, 0))
        _hint(self, "Automikser: mikrofon osoby, która mówi,", row=4, column=1,
              padx=(8, 16), pady=(12, 0))
        _hint(self, "dostaje pierwszeństwo — bez echa i „blachy”.", row=5, column=1,
              padx=(8, 16), pady=(2, 0))
        self.input2_menu = _menu(self, [NO_SECOND])
        self.input2_menu.set(NO_SECOND)
        self.input2_menu.grid(row=5, column=0, sticky="ew", padx=(16, 8), pady=(2, 0))

        meters = ctk.CTkFrame(self, fg_color="transparent")
        meters.grid(row=6, column=0, columnspan=2, sticky="ew", padx=16, pady=(12, 0))
        meters.grid_columnconfigure((1, 3), weight=1)
        self.in_meter = self._meter(meters, "WEJŚCIE", 0)
        self.out_meter = self._meter(meters, "WYJŚCIE", 2)
        self.level_label = _hint(self, "wejście: cisza   •   wyjście: cisza",
                                 row=7, column=0, columnspan=2, padx=16, pady=(2, 14))

    @staticmethod
    def _meter(master, text, col):
        ctk.CTkLabel(master, text=text, font=ctk.CTkFont(size=10), text_color=MUTED).grid(
            row=0, column=col, padx=(0 if col == 0 else 12, 6))
        bar = ctk.CTkProgressBar(master, height=8, progress_color=ACCENT, fg_color=FIELD_BG)
        bar.set(0)
        bar.grid(row=0, column=col + 1, sticky="ew")
        return bar

    def _toggled(self):
        self.on_toggle(bool(self.ai_switch.get()))

    def set_devices(self, input_labels, output_labels, default_in=None, default_out=None):
        self.input_menu.configure(values=[NO_DEVICE] + input_labels)
        self.output_menu.configure(values=[NO_DEVICE] + output_labels)
        self.input_menu.set(default_in if default_in in input_labels else NO_DEVICE)
        self.output_menu.set(default_out if default_out in output_labels else NO_DEVICE)
        # Drugi mikrofon zostaje, jeśli nadal jest na liście (np. po Odśwież)
        previous = self.input2_menu.get()
        self.input2_menu.configure(values=[NO_SECOND] + input_labels)
        self.input2_menu.set(previous if previous in input_labels else NO_SECOND)

    def set_levels(self, incoming, outgoing, gains=None):
        self.in_meter.set(min(1.0, incoming * 4.0))
        self.out_meter.set(min(1.0, outgoing * 4.0))

        def tag(v):
            if v < 1e-4:
                return "cisza"
            return "szum tła" if v < 0.015 else "sygnał"
        text = f"wejście: {tag(incoming)}   •   wyjście: {tag(outgoing)}"
        if gains:
            text += "   •   miks: " + " / ".join(
                f"mik {i} {share * 100:.0f}%" for i, share in enumerate(gains, 1))
        self.level_label.configure(text=text)

    def selection(self):
        """(mikrofon, wyjście, drugi mikrofon albo NO_SECOND)."""
        return self.input_menu.get(), self.output_menu.get(), self.input2_menu.get()


class App(ctk.CTk):
    def __init__(self, denoiser: DenoiserEngine, engine: AudioEngine):
        super().__init__()
        self.denoiser = denoiser
        self.engine = engine
        self._device_map = {}
        self._reported_errors = False

        ctk.set_appearance_mode("dark")
        self.title("AudioAI Denoiser")
        self.geometry("780x830")
        self.minsize(720, 810)
        self.configure(fg_color="#161717")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.grid_columnconfigure(0, weight=1)

        self._build_header()
        self._build_control_panel()
        self.mic_card = MicCard(self, on_toggle=lambda on: self.engine.set_ai(PIPELINE, on))
        self.mic_card.grid(row=2, column=0, sticky="ew", padx=24, pady=8)
        self._build_settings()

        self._refresh_devices()
        self._autoload_weights()
        self._poll_telemetry()

    # ------------------------------------------------------------ layout ---
    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 8))
        header.grid_columnconfigure(0, weight=1)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(title_box, text="AudioAI Denoiser",
                     font=ctk.CTkFont(size=22, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(title_box, text="Odszumianie mikrofonu w czasie rzeczywistym",
                     font=ctk.CTkFont(size=12), text_color=MUTED).pack(anchor="w")

        self.model_status_dot = ctk.CTkLabel(header, text="●", text_color=DANGER,
                                             font=ctk.CTkFont(size=16))
        self.model_status_dot.grid(row=0, column=1, sticky="e", padx=(0, 6))
        self.model_status_label = ctk.CTkLabel(header, text="Model: brak wag",
                                               font=ctk.CTkFont(size=12), text_color=MUTED)
        self.model_status_label.grid(row=0, column=2, sticky="e")

    def _build_control_panel(self):
        panel = ctk.CTkFrame(self, corner_radius=12, fg_color=CARD_BG)
        panel.grid(row=1, column=0, sticky="ew", padx=24, pady=8)
        panel.grid_columnconfigure(1, weight=1)

        self.start_button = ctk.CTkButton(
            panel, text="▶   START", width=190, height=52,
            font=ctk.CTkFont(size=17, weight="bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER, corner_radius=10,
            command=self._toggle_engine)
        self.start_button.grid(row=0, column=0, rowspan=2, padx=18, pady=16)

        self.stream_status = ctk.CTkLabel(panel, text="Status: zatrzymany",
                                          font=ctk.CTkFont(size=13, weight="bold"), anchor="w")
        self.stream_status.grid(row=0, column=1, sticky="sw", padx=8)
        self.latency_label = ctk.CTkLabel(panel, text="Opóźnienie: — ms", font=ctk.CTkFont(size=12),
                                          text_color=MUTED, anchor="w")
        self.latency_label.grid(row=1, column=1, sticky="nw", padx=8)

        side = ctk.CTkFrame(panel, fg_color="transparent")
        side.grid(row=0, column=2, rowspan=2, padx=18)
        for text, cmd in (("⟳ Odśwież urządzenia", self._refresh_devices),
                          ("🎙 Sprawdź mikrofon", self._check_mic)):
            ctk.CTkButton(side, text=text, width=160, height=28, fg_color=FIELD_BG,
                          hover_color="#3A3A3A", font=ctk.CTkFont(size=12),
                          command=cmd).pack(pady=3)

    def _build_settings(self):
        card = ctk.CTkFrame(self, corner_radius=12, fg_color=CARD_BG)
        card.grid(row=3, column=0, sticky="ew", padx=24, pady=(8, 20))
        card.grid_columnconfigure((0, 1, 2), weight=1, uniform="set")

        ctk.CTkLabel(card, text="Ustawienia", font=ctk.CTkFont(size=15, weight="bold"),
                     anchor="w").grid(row=0, column=0, columnspan=3, sticky="ew", padx=16, pady=(14, 8))

        _hint(card, "Wagi modelu (.pth)", row=1, column=0, padx=16)
        self.weights_button = ctk.CTkButton(card, text="Wczytaj wagi…", fg_color=FIELD_BG,
                                            hover_color="#3A3A3A", command=self._pick_weights)
        self.weights_button.grid(row=2, column=0, sticky="ew", padx=16)
        self.weights_label = _hint(card, "nie załadowano", row=3, column=0, padx=16, pady=(4, 12))

        _hint(card, "Obliczenia", row=1, column=1, padx=16)
        backends = available_backends()
        self.backend_menu = _menu(card, backends)
        self.backend_menu.configure(command=self._change_backend)
        self.backend_menu.set(backends[0])
        self.backend_menu.grid(row=2, column=1, sticky="ew", padx=16)
        self.backend_label = _hint(card, "CPU zalecane (ramki 10 ms)", row=3, column=1,
                                   padx=16, pady=(4, 12))

        _hint(card, "Paczka audio (opóźnienie ↔ odporność)", row=1, column=2, padx=16)
        self.chunk_slider = ctk.CTkSlider(card, from_=0, to=len(CHUNK_OPTIONS) - 1,
                                          number_of_steps=len(CHUNK_OPTIONS) - 1,
                                          progress_color=ACCENT, command=self._chunk_changed)
        self.chunk_slider.set(1)
        self.chunk_slider.grid(row=2, column=2, sticky="ew", padx=16, pady=(6, 0))
        self.chunk_label = _hint(card, "", row=3, column=2, padx=16, pady=(4, 12))
        self._chunk_changed(None)

        lo, hi = self.denoiser.strength_range
        self.strength_slider, self.strength_label = self._slider_row(
            card, 4, "Siła wyciszania — 1.0 = surowa sieć, 2.0 = dwa razy więcej dB tłumienia "
                     "(w pauzach automatycznie mocniej)",
            lo, hi, int(round((hi - lo) * 10)), self._strength_changed)
        self.strength_slider.set(self.denoiser.strength)
        self._strength_changed(self.denoiser.strength)

        self.output_gain_slider, self.output_gain_label = self._slider_row(
            card, 6, "Głośność wyjścia — cały sygnał wysyłany do Discorda",
            0.5, 4.0, 35, self._output_gain_changed, last=True)
        self.output_gain_slider.set(self.denoiser.output_gain)
        self._output_gain_changed(self.denoiser.output_gain)

    @staticmethod
    def _slider_row(card, row, text, lo, hi, steps, command, last=False):
        _hint(card, text, row=row, column=0, columnspan=3, padx=16, pady=(4, 0))
        slider = ctk.CTkSlider(card, from_=lo, to=hi, number_of_steps=steps,
                               progress_color=ACCENT, command=command)
        slider.grid(row=row + 1, column=0, columnspan=2, sticky="ew", padx=16, pady=(6, 0))
        label = _hint(card, "", row=row + 1, column=2, padx=16, pady=(6, 16 if last else 8))
        return slider, label

    # ------------------------------------------------------- device logic ---
    def _refresh_devices(self):
        inputs, outputs = audio_engine.list_devices()
        self._device_map = {label: idx for idx, label in inputs + outputs}
        in_labels = [label for _, label in inputs]
        out_labels = [label for _, label in outputs]
        default_in_idx, _ = audio_engine.wasapi_defaults()
        default_mic = next((lab for i, lab in inputs if i == default_in_idx), None)
        if default_mic and any(x in default_mic.lower() for x in ("cable", "stereo mix", "steam")):
            default_mic = self._best_label(in_labels, want=("microphone", "mikrofon"),
                                           avoid=("cable", "steam", "stereo mix"))
        cable_in = self._best_label(out_labels, want=("cable input",), avoid=("cable output", "16ch"))
        self.mic_card.set_devices(in_labels, out_labels, default_in=default_mic, default_out=cable_in)

    @staticmethod
    def _best_label(labels, want, avoid=()):
        """Pierwsza etykieta zawierająca któreś z `want`, bez `avoid`.
        Lista jest już posortowana (WASAPI na górze), więc bierzemy pierwszą."""
        for label in labels:
            low = label.lower()
            if any(a in low for a in avoid):
                continue
            if any(w in low for w in want):
                return label
        return None

    def _check_mic(self):
        in_label = self.mic_card.selection()[0]
        if in_label == NO_DEVICE:
            messagebox.showwarning("Brak mikrofonu", "Wybierz fizyczny mikrofon jako wejście.")
            return
        idx = self._device_map.get(in_label)
        self.stream_status.configure(text="Status: sprawdzam mikrofon… mów teraz")

        def worker():
            try:
                rms = audio_engine.measure_input_rms(idx)
            except Exception as exc:
                self.after(0, lambda e=exc: messagebox.showerror("Błąd mikrofonu", str(e)))
                return

            def done():
                self.stream_status.configure(text="Status: zatrzymany", text_color="#DCDCDC")
                if rms < 1e-4:
                    messagebox.showwarning(
                        "Mikrofon milczy",
                        f"Wybrane urządzenie:\n{in_label}\n\n"
                        "Nie złapałem żadnego sygnału. Najczęstsze przyczyny:\n"
                        "• to nie jest mikrofon, do którego mówisz "
                        "(masz Realtek i USB PnP — spróbuj drugiego)\n"
                        "• Discord trzyma ten mikrofon w trybie wyłączności — "
                        "zamknij test w Discordzie i sprawdź ponownie\n"
                        "• Windows: Ustawienia → Prywatność → Mikrofon → "
                        "włącz dostęp dla aplikacji klasycznych")
                else:
                    messagebox.showinfo(
                        "Mikrofon działa",
                        f"{in_label}\n\nPoziom RMS = {rms:.4f}\n"
                        "Ustaw Wyjście = CABLE Input, w Discordzie Mikrofon = CABLE Output, "
                        "potem START.")
            self.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _chunk_value(self):
        return CHUNK_OPTIONS[int(round(self.chunk_slider.get()))]

    def _chunk_changed(self, _value):
        chunk = self._chunk_value()
        self.chunk_label.configure(text=f"{chunk} próbek ({chunk / 16:.0f} ms)")

    def _strength_changed(self, value):
        self.denoiser.strength = float(value)
        self.strength_label.configure(text=f"×{float(value):.1f}")

    def _output_gain_changed(self, value):
        self.denoiser.output_gain = float(value)
        self.output_gain_label.configure(text=f"×{float(value):.2f}")

    # ------------------------------------------------------- start / stop ---
    def _toggle_engine(self):
        if self.engine.running:
            self.engine.stop()
            self._set_running_ui(False)
            return
        if not self.denoiser.ready:
            messagebox.showwarning("Brak modelu", "Najpierw wczytaj wagi modelu (.pth).")
            return
        in_label, out_label, in2_label = self.mic_card.selection()
        if in_label == NO_DEVICE or out_label == NO_DEVICE:
            messagebox.showwarning("Brak urządzeń", "Wybierz mikrofon (wejście) i CABLE Input (wyjście).")
            return
        if in2_label == in_label:
            messagebox.showwarning("Ten sam mikrofon",
                                   "Wejście 2 to to samo urządzenie co Wejście 1.\n"
                                   "Wybierz inny mikrofon albo „brak”.")
            return
        config = {
            "name": PIPELINE,
            "input_device": self._device_map[in_label],
            "input_device2": (None if in2_label == NO_SECOND
                              else self._device_map[in2_label]),
            "output_device": self._device_map[out_label],
            "block_size": self._chunk_value(),
            "ai_enabled": bool(self.mic_card.ai_switch.get()),
        }

        # Otwieranie strumieni bywa wolne - robimy to poza wątkiem GUI
        self._reported_errors = False
        self.start_button.configure(state="disabled", text="…")

        def worker():
            try:
                self.engine.start([config])
                self.after(0, lambda: self._set_running_ui(True))
            except Exception as exc:
                self.after(0, lambda e=exc: self._start_failed(e))

        threading.Thread(target=worker, daemon=True).start()

    def _set_running_ui(self, running):
        if running:
            self.start_button.configure(state="normal", text="■   STOP",
                                        fg_color=DANGER, hover_color=DANGER_HOVER)
            self.stream_status.configure(text="Status: przetwarzanie aktywne", text_color=ACCENT)
        else:
            self.start_button.configure(state="normal", text="▶   START",
                                        fg_color=ACCENT, hover_color=ACCENT_HOVER)
            self.stream_status.configure(text="Status: zatrzymany", text_color="#DCDCDC")
            self.latency_label.configure(text="Opóźnienie: — ms")
            self.mic_card.set_levels(0.0, 0.0)

    def _start_failed(self, exc):
        self._set_running_ui(False)
        messagebox.showerror("Błąd uruchamiania strumienia", str(exc))

    # --------------------------------------------------------- settings ---
    def _autoload_weights(self):
        path = default_weights_path()
        if path:
            self._load_weights_async(path)

    def _pick_weights(self):
        path = filedialog.askopenfilename(
            title="Wybierz plik wag modelu",
            filetypes=[("Wagi PyTorch", "*.pth"), ("Wszystkie pliki", "*.*")])
        if path:
            self._load_weights_async(path)

    def _load_weights_async(self, path):
        self.weights_label.configure(text="ładowanie…")

        def worker():
            try:
                self.denoiser.load_weights(path)
                self.after(0, lambda: self._weights_loaded(path))
            except Exception as exc:
                self.after(0, lambda e=exc: self._weights_failed(e))

        threading.Thread(target=worker, daemon=True).start()

    def _weights_loaded(self, path):
        self.weights_label.configure(text=os.path.basename(path))
        self.model_status_dot.configure(text_color=ACCENT)
        self.model_status_label.configure(text="Model: RNNoise2 (autorski, 16 kHz)")
        self.strength_slider.set(self.denoiser.strength)
        self._strength_changed(self.denoiser.strength)

    def _weights_failed(self, exc):
        self.weights_label.configure(text="błąd ładowania")
        messagebox.showerror("Błąd wag modelu", str(exc))

    def _change_backend(self, backend_name):
        self.backend_label.configure(text="przełączanie…")

        def worker():
            try:
                self.denoiser.set_backend(backend_name)
                self.after(0, lambda: self.backend_label.configure(text=f"aktywne: {backend_name}"))
            except Exception as exc:
                self.after(0, lambda e=exc: messagebox.showerror("Błąd backendu", str(e)))

        threading.Thread(target=worker, daemon=True).start()

    # -------------------------------------------------------- telemetry ---
    def _poll_telemetry(self):
        if self.engine.running:
            latency = self.engine.latency_ms()
            dropouts = self.engine.underruns()
            text = f"Opóźnienie: {latency:.0f} ms" if latency is not None else "Opóźnienie: — ms"
            if dropouts:
                # Przerwy oznaczają, że komputer nie nadąża - większa paczka zwykle pomaga
                text += f"   •   przerwy w dźwięku: {dropouts} (zwiększ paczkę)"
            for note in self.engine.rate_notes():
                text += f"   •   przeliczanie: {note}"
            self.latency_label.configure(text=text)
            self.mic_card.set_levels(*self.engine.levels().get(PIPELINE, (0.0, 0.0)),
                                     gains=self.engine.mix_gains().get(PIPELINE))

            # Awaria modelu przepuszcza dźwięk bez zmian - trzeba to powiedzieć
            # wprost, bo brzmi identycznie jak wyłączone odszumianie.
            errors = self.engine.errors()
            if errors and not self._reported_errors:
                self._reported_errors = True
                self.stream_status.configure(text="Status: AI wyłączone (awaria)", text_color=DANGER)
                messagebox.showerror("Model przestał przetwarzać",
                                     "Dźwięk jest przepuszczany bez odszumiania.\n\n"
                                     + "\n\n".join(errors.values()))
        self.after(400, self._poll_telemetry)

    def _on_close(self):
        self.engine.stop()
        self.destroy()
