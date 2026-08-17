"""PPO training infrastructure with recurrent historical self-play by default."""

from volleyball_rl.training.config import TrainingConfig
from volleyball_rl.training.paired_curriculum import PairedCurriculumTrainer
from volleyball_rl.training.self_play_trainer import SelfPlayTrainer

__all__ = ["PairedCurriculumTrainer", "SelfPlayTrainer", "TrainingConfig"]
