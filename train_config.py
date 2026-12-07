"""Konfiguracja treningu RNNoise 0.2 @ 16 kHz (train_rnnoise2.py). Ścieżki danych: rnnoise2_data.py."""

# v2: + hałasy DNS, 5% hałasów odłożone do testów, sekwencje 20 s, EMA wag
RNN2_VERSION = 2
RNN2_CHECKPOINT = "checkpoint_rnnoise2.pth"
RNN2_BEST = "denoiser_rnnoise2_best.pth"

RNN2_COND_SIZE = 128
RNN2_GRU_SIZE = 384           # jak domyślne --gru-size w xiph train_rnnoise.py

RNN2_SEQ_SECONDS = 20         # 2000 ramek, jak sequence_length w xiph
RNN2_BATCH = 16               # 16 × 20 s = tyle samo ramek na krok co 32 × 10 s
RNN2_SEQ_PER_EPOCH = 4000     # ~22 h audio na epokę, każda sekwencja losowana od nowa
RNN2_VAL_SEQ = 128
RNN2_WORKERS = 6

RNN2_LR = 1e-3
RNN2_LR_DECAY = 5e-5          # lr = LR / (1 + decay · krok)
RNN2_GAMMA = 0.25             # wykładnik percepcyjny straty gainów
RNN2_EPOCHS = 300
RNN2_EMA_DECAY = 0.999        # średnia z ~1000 ostatnich kroków (~4 epoki)

# --init: dotrenowanie gotowych wag — mniejszy krok, krótszy plan
RNN2_FINETUNE_LR = 3e-4
RNN2_FINETUNE_EPOCHS = 60

SAVE_EVERY_BATCHES = 500
