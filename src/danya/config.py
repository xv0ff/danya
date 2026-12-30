from pathlib import Path

# Input and generated data paths.
RAW_PATH = Path("data/raw")
PGN_PATH = RAW_PATH / "danya.pgn"
PGN_METADATA_PATH = RAW_PATH / "metadata.json"
TENSORS_PATH = Path("data/tensors")
TENSORS_METADATA_FILENAME = "metadata.json"
CHECKPOINTS_PATH = Path("data/checkpoints")

# Chess.com API client settings.
CHESSCOM_BASE_URL = "https://api.chess.com/pub/player/danielnaroditsky"

# Dataset generation settings.
MAX_CHUNK_SIZE = 100_000
VALIDATION_RATIO = 0.20
DATASET_SEED = 67

# Data loader and batch sampler defaults.
DEFAULT_BATCH_SIZE = 256
DEFAULT_NUM_WORKERS = 4
DEFAULT_PREFETCH_FACTOR = 2
DEFAULT_BLOCK_BATCHES = 8

# Neural network architecture settings.
MODEL_CHANNELS = 64
RESIDUAL_BLOCK_COUNT = 6
MODEL_CONV_KERNEL_SIZE = 3
MODEL_POINTWISE_KERNEL_SIZE = 1
MODEL_VALUE_HIDDEN_SIZE = 256
SE_REDUCTION = 8
AUXILIARY_BINARY_CLASSES = 2
AUXILIARY_CAPTURED_PIECE_CLASSES = 13

# Optimizer and training settings.
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.01
VALUE_LOSS_WEIGHT = 0.25
LOGGING_INTERVAL = 100
OUTCOME_SCALE = 100
ACCURACY_PERCENT_SCALE = 100
TOP_K_ACCURACY = 3
LATEST_CHECKPOINT_NAME = "latest"
BEST_CHECKPOINT_NAME = "best"

# Dataset split names.
TRAINING_SPLIT = "training"
VALIDATION_SPLIT = "validation"
