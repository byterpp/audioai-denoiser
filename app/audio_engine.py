"""Silnik strumieniowy: przechwytywanie audio, odszumianie w locie i odtwarzanie.

Architektura wątków (na każdy tor audio):

  [callback wejścia] -> bufor wejściowy -> [wątek roboczy: AI] -> bufor wyjściowy
                                                                        |
                                                              [callback wyjścia]

Callback PortAudio NIGDY nie liczy sieci neuronowej - tylko kopiuje próbki.
Dzięki temu obliczenia nie powodują trzasków, a GUI pozostaje responsywne.

Wejście i wyjście to dwa OSOBNE strumienie, nie jeden dupleksowy. W typowym
zastosowaniu mikrofon i kabel wirtualny to różne urządzenia z niezależnymi
zegarami; strumień dupleksowy wymaga wspólnego zegara i na Windows często
odmawia otwarcia albo się rozjeżdża.

Model pracuje wyłącznie w 16 kHz, ale urządzenia nie muszą tego wspierać:
WASAPI i WDM-KS przyjmują tylko swoją częstotliwość sprzętową (zwykle 48 kHz)
i przy 16 kHz zwracają "Invalid sample rate". Dlatego strumień otwieramy na
częstotliwości, którą urządzenie faktycznie akceptuje, a przeliczaniem na
16 kHz i z powrotem zajmuje się `Resampler`.
"""
import ctypes
import sys
import threading
import time
from collections import deque
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from app.inference import SAMPLE_RATE

# Kolejność prób: najpierw native urządzenia. 16 kHz na końcu, nie na początku -
# z WASAPI auto_convert Windows *przyjmie* 16 kHz i wtedy potrafi oddawać ciszę
# albo rozjechać mikser, z którego korzysta Discord.
RATE_CANDIDATES = (48000, 44100, SAMPLE_RATE)

# Ile paczek wyjściowych trzymamy w zapasie, żeby przełączenie kontekstu
# w systemie nie spowodowało dziury w dźwięku. Zapas napełniamy prawdziwym
# dźwiękiem przed uruchomieniem wyjścia (patrz Pipeline.start); przy jednej
# paczce zostawały jeszcze 2 dziury na start, przy dwóch jest już czysto.
PREFILL_BLOCKS = 2

# Docelowa długość paczki urządzenia. Krótka paczka = mniejszy bufor sterownika,
# ale częstsze wywołania callbacku; 5 ms to zmierzony punkt, w którym WASAPI
# osiąga swoje minimum, a procesor jeszcze się nie nudzi przełączaniem wątków.
DEVICE_BLOCK_SECONDS = 0.005

# --- Dwa mikrofony ---
# Jeśli jeden mikrofon ma w buforze tyle paczek, a drugi nawet jednej, uznajemy
# drugi za zawieszony (odłączony, uśpiony) i miksujemy go jako ciszę, zamiast
# wstrzymywać cały tor.
STALL_BLOCKS = 4
# Dwa urządzenia mają osobne zegary i jedno zawsze jest odrobinę szybsze, więc
# jego bufor powoli rośnie (rzędu 1 ms na minutę). Gdy zapas przekroczy
# 2 paczki + ten margines, nadmiar wyrzucamy. Margines pokrywa zwykłe
# wahania callbacków, żeby nie ciąć przy każdej nierówności.
DRIFT_SLACK = 480   # próbek przy 16 kHz = 30 ms


_com_state = threading.local()


def ensure_com():
    """Inicjuje COM na bieżącym wątku (Windows).

    WASAPI i WDM-KS to interfejsy COM-owe: uruchomienie strumienia z wątku bez
    zainicjowanego COM kończy się błędem 'Unanticipated host error' -
    AUDCLNT_E_UNSUPPORTED_FORMAT albo WdmSyncIoctl. GUI otwiera strumienie w
    wątku roboczym, żeby nie zamrażać okna, więc bez tego wywołania każdy wybór
    urządzenia WASAPI kończył się błędem.

    Kod wyniku ignorujemy: S_FALSE oznacza "już zainicjowane", a
    RPC_E_CHANGED_MODE - że wątek działa w innym apartamencie (tak jest w wątku
    Tk). W obu przypadkach COM jest sprawne i nie ma czego naprawiać.
    """
    if getattr(_com_state, "ready", False):
        return
    if sys.platform == "win32":
        try:
            ctypes.windll.ole32.CoInitializeEx(None, 0)   # COINIT_MULTITHREADED
        except Exception:
            pass
    _com_state.ready = True


def list_devices():
    """Zwraca (wejściowe, wyjściowe) jako listy (index, etykieta).

    WASAPI jest na początku listy, bo to jedyny sterownik na Windows z niskim
    opóźnieniem: rezerwuje 22 ms na stronę, podczas gdy MME i DirectSound mają
    sztywne 96-120 ms na samym wyjściu (zmierzone na tym komputerze).
    """
    inputs, outputs = [], []
    for idx, dev in enumerate(sd.query_devices()):
        api = sd.query_hostapis(dev["hostapi"])["name"]
        fast = "WASAPI" in api
        label = f"[{idx}] {dev['name']} ({api})" + ("  ⚡ niskie opóźnienie" if fast else "")
        rank = (0 if fast else 1, idx)
        if dev["max_input_channels"] > 0:
            inputs.append((rank, idx, label))
        if dev["max_output_channels"] > 0:
            outputs.append((rank, idx, label))
    return ([(idx, label) for _, idx, label in sorted(inputs)],
            [(idx, label) for _, idx, label in sorted(outputs)])


def wasapi_defaults():
    """Indeksy domyślnego wejścia i wyjścia WASAPI (albo hosta systemowego)."""
    for host in sd.query_hostapis():
        if "WASAPI" in host["name"]:
            return host["default_input_device"], host["default_output_device"]
    din, dout = sd.default.device
    return din, dout


def measure_input_rms(device, seconds=1.5):
    """Nagrywa chwilę z urządzenia i zwraca RMS. Do przycisku 'Sprawdź mikrofon'."""
    ensure_com()
    info = sd.query_devices(device)
    extra = _wasapi_extra(info)
    channels = _channel_count(info, True)
    rate = int(round(info["default_samplerate"]))
    chunks = []

    def cb(indata, frames, t, status):
        chunks.append(indata.copy())

    kwargs = dict(device=device, samplerate=rate, channels=channels,
                  dtype="float32", blocksize=0, latency="low", callback=cb)
    if extra is not None:
        kwargs["extra_settings"] = extra
    stream = sd.InputStream(**kwargs)
    stream.start()
    time.sleep(seconds)
    stream.stop()
    stream.close()
    if not chunks:
        return 0.0
    return float(np.sqrt(np.mean(np.concatenate(chunks) ** 2)))


class Resampler:
    """Przelicza częstotliwość próbkowania w sposób ciągły (strumieniowo).

    `resample_poly` wywołane osobno na każdej paczce dawałoby trzask na każdym
    szwie: filtr FIR potrzebuje próbek z OBU stron przeliczanego miejsca, a na
    brzegach paczki dostawałby zera. Dlatego trzymamy `_hist` próbek historii i
    wypuszczamy tylko te próbki wyjściowe, których filtr w całości nie wychodzi
    poza dane - resztę zostawiamy w `_buf` do następnego wywołania.

    Historia jest wielokrotnością `down` i tyle samo próbek konsumujemy w
    jednym kroku, więc przeliczenie indeksu wejścia na indeks wyjścia zawsze
    wypada całkowite. Dzięki temu strumień nie rozjeżdża się w czasie.
    """

    def __init__(self, src_rate, dst_rate):
        divisor = gcd(int(src_rate), int(dst_rate))
        self.up = int(dst_rate) // divisor
        self.down = int(src_rate) // divisor
        # Filtr resample_poly ma 10*max(up,down) próbek na stronę licząc po
        # nadpróbkowaniu; tu wyrażamy to w próbkach wejściowych.
        self._margin = -(-10 * max(self.up, self.down) // self.up) + 2
        self._hist_len = self.down * (-(-self._margin // self.down))
        self._skip = self._hist_len * self.up // self.down
        self.reset()

    def reset(self):
        self._hist = np.zeros(self._hist_len, dtype=np.float32)
        self._buf = np.zeros(0, dtype=np.float32)

    def process(self, samples):
        self._buf = np.concatenate([self._buf, samples])
        steps = (len(self._buf) - self._margin) // self.down
        if steps <= 0:
            return np.zeros(0, dtype=np.float32)

        consumed = steps * self.down
        merged = np.concatenate([self._hist, self._buf])
        out = resample_poly(merged, self.up, self.down)

        self._hist = merged[consumed:consumed + self._hist_len].copy()
        self._buf = self._buf[consumed:]
        return np.asarray(out[self._skip:self._skip + steps * self.up],
                          dtype=np.float32)


def _wasapi_extra(info):
    """Współdzielony WASAPI z automatyczną konwersją formatu.

    Discord i VB-Cable pracują w trybie współdzielonym na stereofonicznym
    mikserze 48 kHz. Otwarcie jako 1 kanał bez auto_convert potrafi udać się
    formalnie, a potem oddawać ciszę - Windows nie wstawia wtedy macierzy
    kanałów. exclusive=False jest konieczne, żeby Discord mógł jednocześnie
    czytać CABLE Output.
    """
    api = sd.query_hostapis(info["hostapi"])["name"]
    if "WASAPI" not in api:
        return None
    return sd.WasapiSettings(exclusive=False, auto_convert=True)


def _channel_count(info, is_input):
    available = (info["max_input_channels"] if is_input
                 else info["max_output_channels"])
    return 1 if available <= 1 else min(2, available)


def _open_stream(is_input, device, block_at_16k, callback):
    """Otwiera strumień na pierwszej częstotliwości, którą urządzenie przyjmie.

    Zwraca (strumień, częstotliwość, liczba kanałów). Każdą kandydującą
    częstotliwość trzeba naprawdę uruchomić, a nie tylko otworzyć: WASAPI
    pozwala otworzyć strumień na 16 kHz i dopiero przy start() zgłasza
    AUDCLNT_E_UNSUPPORTED_FORMAT.
    """
    ensure_com()
    info = sd.query_devices(device)
    extra = _wasapi_extra(info)
    channels = _channel_count(info, is_input)
    native = int(round(info["default_samplerate"]))
    rates = [native] + [r for r in RATE_CANDIDATES if r != native]

    stream_class = sd.InputStream if is_input else sd.OutputStream
    errors = []
    for rate in rates:
        # WASAPI z auto_convert: blocksize=0 zostawia długość paczki sterownikowi.
        # Sztywna paczka przy 16 kHz na 48-kHz mikserze bywała formalnie OK,
        # a callback dostawał same zera.
        if extra is not None:
            blocksize = 0
        else:
            device_block = int(round(rate * DEVICE_BLOCK_SECONDS))
            blocksize = max(32, min(device_block,
                                    int(round(block_at_16k * rate / SAMPLE_RATE))))
        kwargs = dict(device=device, samplerate=rate, channels=channels,
                      dtype="float32", blocksize=blocksize, latency="low",
                      callback=callback)
        if extra is not None:
            kwargs["extra_settings"] = extra

        # Sonda na OSOBNYM strumieniu. Start/stop na tym, którego potem używamy
        # do gry, na części sterowników WASAPI zostawia callback w ciszy.
        probe_kwargs = dict(kwargs)
        probe_kwargs["callback"] = lambda *a, **k: None
        try:
            probe = stream_class(**probe_kwargs)
            probe.start()
            probe.stop()
            probe.close()
        except Exception as exc:
            errors.append(f"{rate} Hz / {channels} ch: {exc}")
            continue

        try:
            stream = stream_class(**kwargs)
        except Exception as exc:
            errors.append(f"{rate} Hz / {channels} ch: {exc}")
            continue
        return stream, rate, channels

    kind = "wejściowego" if is_input else "wyjściowego"
    raise RuntimeError(
        f"Nie udało się otworzyć urządzenia {kind} „{info['name']}”.\n\n"
        + "\n".join(errors))


class SampleBuffer:
    """Bezpieczny wątkowo bufor próbek (FIFO) oparty na blokach numpy."""

    def __init__(self):
        self._blocks = deque()
        self._size = 0
        self._lock = threading.Lock()

    def push(self, block):
        with self._lock:
            self._blocks.append(block)
            self._size += len(block)

    def size(self):
        with self._lock:
            return self._size

    def pull(self, n, pad=True):
        """Pobiera n próbek. pad=True uzupełnia braki ciszą, pad=False zwraca
        None, gdy nie ma jeszcze kompletu."""
        with self._lock:
            if self._size < n and not pad:
                return None
            out = np.zeros(n, dtype=np.float32)
            filled = 0
            while filled < n and self._blocks:
                block = self._blocks[0]
                take = min(len(block), n - filled)
                out[filled:filled + take] = block[:take]
                if take == len(block):
                    self._blocks.popleft()
                else:
                    self._blocks[0] = block[take:]
                self._size -= take
                filled += take
            return out

    def clear(self):
        with self._lock:
            self._blocks.clear()
            self._size = 0


class AutoMixer:
    """Automikser z podziałem wzmocnienia (gain sharing, metoda Dana Dugana).

    Dwa mikrofony blisko siebie łapią oba głosy, każdy z innym opóźnieniem.
    Zwykła suma daje wtedy filtr grzebieniowy - "blaszany", pusty dźwięk.
    Tu każdy mikrofon dostaje wzmocnienie proporcjonalne do swojego udziału
    w łącznej energii: kto mówi do swojego mikrofonu, ten go "przejmuje",
    a przesłuch w drugim mikrofonie jest ściszany o tyle, o ile jest cichszy.
    Gdy mówicie naraz, oba dostają ~0.7 (-3 dB), więc łączna głośność się
    nie zmienia. Suma kwadratów wzmocnień jest zawsze równa 1.

    Energię mierzymy PO odszumieniu, żeby szum tła nie "kradł" mikrofonu.
    """

    ATTACK_S = 0.01     # szybko oddaje mikrofon temu, kto zaczyna mówić
    RELEASE_S = 0.25    # wolno puszcza, żeby nie przełączało w pół słowa
    FLOOR = 1e-7        # ~ -70 dBFS: w ciszy oba mikrofony po równo

    def __init__(self, count):
        self.count = count
        self.env = np.zeros(count)
        self.gains = np.full(count, 1.0 / np.sqrt(count))

    def mix(self, blocks):
        n = len(blocks[0])
        dt = n / SAMPLE_RATE
        power = np.array([float(np.mean(b * b)) if len(b) else 0.0 for b in blocks])
        coef = np.where(power > self.env, np.exp(-dt / self.ATTACK_S),
                        np.exp(-dt / self.RELEASE_S))
        self.env = coef * self.env + (1.0 - coef) * power
        target = np.sqrt((self.env + self.FLOOR)
                         / (self.env.sum() + self.FLOOR * self.count))

        # Płynne przejście wzmocnienia w obrębie paczki - skok na granicy
        # paczki byłby słyszalny jako cichy trzask.
        ramp = np.arange(n, dtype=np.float32) / n
        out = np.zeros(n, dtype=np.float32)
        for gain_from, gain_to, block in zip(self.gains, target, blocks):
            out += (gain_from + (gain_to - gain_from) * ramp) * block
        self.gains = target
        # Przy mówieniu naraz szczyty mogą się zsumować ponad pełną skalę
        return np.clip(out, -0.99, 0.99)


class _Input:
    """Jedno urządzenie wejściowe: strumień, przeliczanie na 16 kHz, bufor."""

    def __init__(self, device, block_size):
        self.buf = SampleBuffer()
        self.peak = 0.0
        self.rs = None
        self.stream, self.rate, self.channels = _open_stream(
            True, device, block_size, self._on_input)
        # Przeliczamy tylko wtedy, gdy urządzenie nie dało nam 16 kHz
        if self.rate != SAMPLE_RATE:
            self.rs = Resampler(self.rate, SAMPLE_RATE)

    def _on_input(self, indata, frames, time_info, status):
        # Model jest mono. WASAPI na kablu i słuchawkach jest stereo - bierzemy
        # średnią, żeby nie zgubić kanału, na którym siedzi sygnał.
        block = (indata[:, 0].copy() if indata.shape[1] == 1
                 else indata.mean(axis=1).astype(np.float32))
        peak = float(np.max(np.abs(block))) if len(block) else 0.0
        self.peak = max(peak, self.peak * 0.85)
        if self.rs is not None:
            block = self.rs.process(block)
        self.buf.push(block)

    def reset(self):
        self.buf.clear()
        if self.rs is not None:
            self.rs.reset()

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


class Pipeline:
    """Jeden tor audio: mikrofon (albo dwa, zmiksowane) -> AI -> wyjście."""

    def __init__(self, name, denoiser, input_device, output_device,
                 block_size, ai_enabled=True, input_device2=None):
        self.name = name
        self.denoiser = denoiser
        self.block_size = int(block_size)
        self.ai_enabled = threading.Event()
        if ai_enabled:
            self.ai_enabled.set()

        self._out_buf = SampleBuffer()
        self._stop = threading.Event()
        self._infer_ms = 0.0
        self._underruns = 0
        self._out_peak = 0.0
        self.error = None

        self.inputs = []
        try:
            for device in (input_device, input_device2):
                if device is not None:
                    self.inputs.append(_Input(device, self.block_size))
            self._out_stream, self.out_rate, self.out_channels = _open_stream(
                False, output_device, self.block_size, self._on_output)
        except Exception:
            for inp in self.inputs:
                inp.close()
            raise

        # Każdy mikrofon ma własny stan sieci (GRU pamięta historię sygnału)
        self.adapters = [denoiser.new_session() for _ in self.inputs]
        self.mixer = AutoMixer(len(self.inputs)) if len(self.inputs) > 1 else None
        self._out_rs = (Resampler(SAMPLE_RATE, self.out_rate)
                        if self.out_rate != SAMPLE_RATE else None)
        self._worker = threading.Thread(target=self._run, name=f"ai-{name}", daemon=True)

    def _on_output(self, outdata, frames, time_info, status):
        chunk = self._out_buf.pull(frames, pad=False)
        if chunk is None:
            outdata.fill(0.0)
            self._underruns += 1
            return
        # Wpisujemy ten sam mono na wszystkie kanały. Samo outdata[:, 0] na
        # stereofonicznym WASAPI zostawia prawy kanał zerowy, a Discord bywa
        # ustawiony na "tylko prawy" albo miesza do ciszy.
        outdata[:] = chunk.reshape(-1, 1)
        peak = float(np.max(np.abs(chunk))) if len(chunk) else 0.0
        self._out_peak = max(peak, self._out_peak * 0.85)

    # --- wątek roboczy: sieć neuronowa ---
    def _apply_output_gain(self, block):
        gain = self.denoiser.output_gain
        if abs(gain - 1.0) < 1e-6:
            return block
        block = block * gain
        peak = float(np.max(np.abs(block)))
        if peak > 0.99:
            block = block * (0.99 / peak)
        return block

    def _next_blocks(self):
        """Po jednej paczce z każdego mikrofonu albo None, gdy trzeba czekać."""
        n = self.block_size
        if len(self.inputs) == 1:
            block = self.inputs[0].buf.pull(n, pad=False)
            return None if block is None else [block]

        sizes = [inp.buf.size() for inp in self.inputs]
        if min(sizes) >= n:
            blocks = [inp.buf.pull(n) for inp in self.inputs]
        elif max(sizes) >= n * STALL_BLOCKS:
            # Jeden mikrofon nie dostarcza próbek - drugi gra dalej, a za
            # brakujący wstawiamy ciszę.
            blocks = [inp.buf.pull(n, pad=True) for inp in self.inputs]
        else:
            return None

        # Dryf zegarów: szybszy mikrofon zbiera zapas, który podnosiłby jego
        # opóźnienie względem drugiego. Wyrzucamy nadmiar.
        limit = 2 * n + DRIFT_SLACK
        for inp in self.inputs:
            excess = inp.buf.size() - limit
            if excess > 0:
                inp.buf.pull(excess)
        return blocks

    def _run(self):
        while not self._stop.is_set():
            blocks = self._next_blocks()
            if blocks is None:
                time.sleep(0.002)
                continue

            if self.ai_enabled.is_set():
                start = time.perf_counter()
                try:
                    blocks = [adapter.process(block)
                              for adapter, block in zip(self.adapters, blocks)]
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    print(f"\n!!! KRYTYCZNY BŁĄD MODELU: {self.error} !!!\n")
                    self.ai_enabled.clear()
                self._infer_ms = (time.perf_counter() - start) * 1000.0
            else:
                self._infer_ms = 0.0

            blocks = [np.asarray(b, dtype=np.float32) for b in blocks]
            if self.mixer is not None:
                length = max(len(b) for b in blocks)
                blocks = [b if len(b) == length else np.pad(b, (0, length - len(b)))
                          for b in blocks]
                block = self.mixer.mix(blocks)
            else:
                block = blocks[0]
            block = self._apply_output_gain(block)
            if self._out_rs is not None:
                block = self._out_rs.process(block)
            self._out_buf.push(block)

    def start(self):
        # Wyjście uruchamiamy dopiero, gdy w buforze jest już zapas PRAWDZIWEGO
        # dźwięku. Wcześniejsza wersja wstrzykiwała ciszę i mimo to trzaskała na
        # starcie, bo strumień wyjściowy zaczynał grać, gdy sieć nie zdążyła
        # jeszcze policzyć pierwszej paczki (zmierzone: 8-15 dziur na WASAPI).
        ensure_com()
        # Próbne uruchomienie przy wyborze częstotliwości zdążyło wpuścić kilka
        # milisekund próbek jeszcze bez przeliczania - te trzeba wyrzucić.
        for inp in self.inputs:
            inp.reset()
        self._out_buf.clear()
        # Przy tej samej próbie bufor wyjściowy był z założenia pusty, więc
        # callback zdążył policzyć kilka "dziur". Nie są prawdziwe.
        self._underruns = 0
        if self._out_rs is not None:
            self._out_rs.reset()

        self._worker.start()
        for inp in self.inputs:
            inp.stream.start()

        cushion = int(round(self.block_size * PREFILL_BLOCKS
                            * self.out_rate / SAMPLE_RATE))
        deadline = time.monotonic() + 1.0
        while self._out_buf.size() < cushion and time.monotonic() < deadline:
            time.sleep(0.001)
        self._out_stream.start()

    def stop(self):
        ensure_com()
        self._stop.set()
        self._worker.join(timeout=2.0)
        for inp in self.inputs:
            inp.close()
        try:
            self._out_stream.stop()
            self._out_stream.close()
        except Exception:
            pass
        for inp in self.inputs:
            inp.buf.clear()
        self._out_buf.clear()

    def latency_ms(self):
        """Sumaryczne opóźnienie toru: bufory urządzeń + paczka + zapas
        odtwarzania + algorytm + czas liczenia sieci. Przy dwóch mikrofonach
        liczy się wolniejszy z nich."""
        block_ms = self.block_size / SAMPLE_RATE * 1000.0
        algo_ms = self.denoiser.algorithmic_latency / SAMPLE_RATE * 1000.0

        def driver(stream):
            if not stream.active:
                return 0.0
            return float(np.atleast_1d(stream.latency)[0]) * 1000.0

        driver_ms = (max(driver(inp.stream) for inp in self.inputs)
                     + driver(self._out_stream))
        return (block_ms * (1 + PREFILL_BLOCKS) + algo_ms + driver_ms + self._infer_ms)

    @property
    def underruns(self):
        return self._underruns

    def levels(self):
        """Szczyt wejścia (głośniejszy mikrofon) i wyjścia 0..1, do miernika."""
        return max(inp.peak for inp in self.inputs), self._out_peak

    def mix_gains(self):
        """Udział każdego mikrofonu w miksie 0..1 (None przy jednym mikrofonie)."""
        if self.mixer is None:
            return None
        return [float(g * g) for g in self.mixer.gains]

    def rate_note(self):
        """Opis częstotliwości toru - tylko gdy trzeba było przeliczać."""
        parts = []
        for number, inp in enumerate(self.inputs, 1):
            if inp.rate != SAMPLE_RATE:
                label = "wejście" if len(self.inputs) == 1 else f"mikrofon {number}"
                parts.append(f"{label} {inp.rate // 1000} kHz")
        if self.out_rate != SAMPLE_RATE:
            parts.append(f"wyjście {self.out_rate // 1000} kHz")
        return ", ".join(parts)


class AudioEngine:
    """Zarządza wszystkimi torami. Wywoływany wyłącznie z wątku GUI."""

    def __init__(self, denoiser):
        self.denoiser = denoiser
        self.pipelines = {}

    @property
    def running(self):
        return bool(self.pipelines)

    def start(self, pipeline_configs):
        try:
            for cfg in pipeline_configs:
                self.pipelines[cfg["name"]] = Pipeline(denoiser=self.denoiser, **cfg)
            for pipe in self.pipelines.values():
                pipe.start()
        except Exception:
            self.stop()
            raise

    def stop(self):
        for pipe in self.pipelines.values():
            try:
                pipe.stop()
            except Exception:
                pass
        self.pipelines.clear()

    def set_ai(self, name, enabled):
        pipe = self.pipelines.get(name)
        if pipe:
            if enabled:
                for adapter in pipe.adapters:
                    adapter.reset()
                pipe.error = None
                pipe.ai_enabled.set()
            else:
                pipe.ai_enabled.clear()

    def latency_ms(self):
        if not self.pipelines:
            return None
        return max(pipe.latency_ms() for pipe in self.pipelines.values())

    def underruns(self):
        return sum(pipe.underruns for pipe in self.pipelines.values())

    def errors(self):
        """{nazwa toru: opis awarii modelu} - puste, gdy wszystko liczy się OK."""
        return {name: pipe.error for name, pipe in self.pipelines.items()
                if pipe.error}

    def levels(self):
        """{nazwa: (wejście, wyjście)} - poziomy 0..1."""
        return {name: pipe.levels() for name, pipe in self.pipelines.items()}

    def mix_gains(self):
        """{nazwa: [udział mikrofonu 1, mikrofonu 2]} - tylko tory z dwoma."""
        return {name: pipe.mix_gains() for name, pipe in self.pipelines.items()
                if pipe.mix_gains() is not None}

    def rate_notes(self):
        notes = [pipe.rate_note() for pipe in self.pipelines.values()]
        return sorted({note for note in notes if note})
