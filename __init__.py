# config/__init__.py
from .model_config import GEMMA3_SCANDINAVIAN_CONFIG, GEMMA3_SMALL_CONFIG
from .training_config import TRAINING_CONFIG, DEBUG_TRAINING_CONFIG

# scandinavian_gemma3/__init__.py
"""scandinavian gemma3 - training gemma 3 on scandinavian data"""

__version__ = "0.1.0"

from .model.gemma3 import Gemma3Model
from .data.tokenizer import create_scandinavian_tokenizer, load_or_create_tokenizer
from .data.processor import ScandinavianDataProcessor
from .data.dataset import ScandinavianIterableDataset
from .training.trainer import Gemma3Trainer
from .utils.generation import generate_text, batch_generate

# scandinavian_gemma3/model/__init__.py
from .gemma3 import Gemma3Model, TransformerBlock
from .attention import GroupedQueryAttention
from .layers import FeedForward, RMSNorm
from .rope import compute_rope_params, apply_rope

# scandinavian_gemma3/data/__init__.py
from .tokenizer import create_scandinavian_tokenizer, load_or_create_tokenizer
from .processor import ScandinavianDataProcessor
from .dataset import ScandinavianIterableDataset

# scandinavian_gemma3/training/__init__.py
from .trainer import Gemma3Trainer

# scandinavian_gemma3/utils/__init__.py
from .generation import generate_text, batch_generate