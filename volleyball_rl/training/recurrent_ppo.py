"""Version-matched recurrent PPO policy and chronological rollout storage."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.buffers import (
    RecurrentRolloutBuffer,
    RecurrentRolloutBufferSamples,
)
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class TeamFeatureEncoder(BaseFeaturesExtractor):
    """Small trainable observation encoder; actor/critic receive separate copies."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        input_dim = int(np.prod(observation_space.shape))
        self.network = th.nn.Sequential(
            th.nn.Flatten(),
            th.nn.Linear(input_dim, features_dim),
            th.nn.Tanh(),
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.network(observations)


class TruncatedRecurrentRolloutBuffer(RecurrentRolloutBuffer):
    """Recurrent buffer with whole-sequence shuffling and bounded BPTT chunks.

    LSTM states stored by ``RecurrentRolloutBuffer.add`` are the states at the
    *beginning* of each transition. Chronological chunks are split at episode
    starts, environment boundaries, and ``sequence_length``. The inherited
    sampler restores the recorded state at every resulting sequence start and
    pads shorter sequences with a loss mask.
    """

    def __init__(
        self,
        *args: Any,
        sequence_length: int,
        **kwargs: Any,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self.sequence_length = int(sequence_length)
        self.step_metadata: np.ndarray
        self.last_sequence_indices: list[np.ndarray] = []
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        self.step_metadata = np.empty((self.buffer_size, self.n_envs), dtype=object)
        self.step_metadata.fill(None)
        self.last_sequence_indices = []

    def record_step_metadata(
        self, position: int, infos: list[dict[str, Any]]
    ) -> None:
        if not 0 <= position < self.buffer_size:
            raise IndexError("Rollout metadata position is outside the buffer")
        if len(infos) != self.n_envs:
            raise ValueError("One metadata record is required per environment")
        for env_index, info in enumerate(infos):
            self.step_metadata[position, env_index] = {
                "learner_side": info.get("physical_team"),
                "opponent_id": info.get("opponent_id"),
                "opponent_type": info.get("opponent_type"),
                "episode_id": info.get("episode_id"),
            }

    def _prepare_flattened(self) -> None:
        if self.generator_ready:
            return
        for tensor in (
            "hidden_states_pi",
            "cell_states_pi",
            "hidden_states_vf",
            "cell_states_vf",
        ):
            self.__dict__[tensor] = self.__dict__[tensor].swapaxes(1, 2)
        for tensor in (
            "observations",
            "actions",
            "values",
            "log_probs",
            "advantages",
            "returns",
            "hidden_states_pi",
            "cell_states_pi",
            "hidden_states_vf",
            "cell_states_vf",
            "episode_starts",
        ):
            self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
        self.step_metadata = self.swap_and_flatten(self.step_metadata)
        self.generator_ready = True

    def _chronological_sequences(self) -> list[np.ndarray]:
        sequences: list[np.ndarray] = []
        for env_index in range(self.n_envs):
            offset = env_index * self.buffer_size
            start = offset
            for timestep in range(1, self.buffer_size):
                index = offset + timestep
                at_episode_start = bool(self.episode_starts[index])
                at_bptt_limit = index - start >= self.sequence_length
                if at_episode_start or at_bptt_limit:
                    sequences.append(np.arange(start, index, dtype=np.int64))
                    start = index
            sequences.append(
                np.arange(start, offset + self.buffer_size, dtype=np.int64)
            )
        return [sequence for sequence in sequences if sequence.size]

    def get(
        self, batch_size: int | None = None
    ) -> Generator[RecurrentRolloutBufferSamples, None, None]:
        assert self.full, "Rollout buffer must be full before sampling"
        self._prepare_flattened()
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        sequences = self._chronological_sequences()
        np.random.shuffle(sequences)
        self.last_sequence_indices = [sequence.copy() for sequence in sequences]
        env_change = np.zeros(
            (self.buffer_size * self.n_envs, 1), dtype=np.float32
        )
        for sequence in sequences:
            env_change[int(sequence[0]), 0] = 1.0

        batch: list[np.ndarray] = []
        transitions = 0
        for sequence in sequences:
            if batch and transitions + len(sequence) > batch_size:
                indices = np.concatenate(batch)
                yield self._get_samples(indices, env_change)
                batch = []
                transitions = 0
            batch.append(sequence)
            transitions += len(sequence)
        if batch:
            yield self._get_samples(np.concatenate(batch), env_change)


class TruncatedRecurrentPPO(RecurrentPPO):
    """RecurrentPPO using the bounded chronological buffer above."""

    def __init__(
        self,
        *args: Any,
        sequence_length: int = 20,
        **kwargs: Any,
    ) -> None:
        self.sequence_length = int(sequence_length)
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        lstm = self.policy.lstm_actor
        hidden_shape = (
            self.n_steps,
            lstm.num_layers,
            self.n_envs,
            lstm.hidden_size,
        )
        self.rollout_buffer = TruncatedRecurrentRolloutBuffer(
            self.n_steps,
            self.observation_space,
            self.action_space,
            hidden_shape,
            self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            sequence_length=self.sequence_length,
        )


class FrozenRecurrentPolicyAdapter:
    """Inference-only policy copy with private recurrent state."""

    def __init__(
        self,
        policy: Any,
        *,
        opponent_id: str,
        opponent_type: str,
        snapshot_epoch: int | None = None,
    ) -> None:
        constructor = policy._get_constructor_parameters()
        if hasattr(policy, "lstm_actor"):
            constructor.update(
                {
                    "lstm_hidden_size": policy.lstm_actor.hidden_size,
                    "n_lstm_layers": policy.lstm_actor.num_layers,
                    "shared_lstm": policy.shared_lstm,
                    "enable_critic_lstm": policy.enable_critic_lstm,
                    "share_features_extractor": policy.share_features_extractor,
                    "lstm_kwargs": policy.lstm_kwargs,
                }
            )
        self.policy = policy.__class__(**constructor).to(policy.device)
        self.policy.load_state_dict(policy.state_dict())
        self.policy.set_training_mode(False)
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)
        self.opponent_id = opponent_id
        self.opponent_type = opponent_type
        self.opponent_snapshot_epoch = snapshot_epoch
        self._state: tuple[np.ndarray, ...] | None = None
        self._episode_start = np.ones(1, dtype=bool)

    def predict(
        self, observation: np.ndarray, *, deterministic: bool = False
    ) -> np.ndarray:
        action, self._state = self.policy.predict(
            observation,
            state=self._state,
            episode_start=self._episode_start,
            deterministic=deterministic,
        )
        self._episode_start[...] = False
        return np.asarray(action, dtype=np.float32)

    def reset(self, seed: int | None = None) -> None:
        del seed
        self._state = None
        self._episode_start[...] = True

    @property
    def actor_state(self) -> tuple[np.ndarray, ...] | None:
        return self._state

    def parameter_snapshot(self) -> tuple[th.Tensor, ...]:
        return tuple(parameter.detach().cpu().clone() for parameter in self.policy.parameters())


def frozen_policy_copy(
    model: Any,
    *,
    opponent_id: str,
    opponent_type: str,
    snapshot_epoch: int | None = None,
) -> FrozenRecurrentPolicyAdapter:
    return FrozenRecurrentPolicyAdapter(
        model.policy,
        opponent_id=opponent_id,
        opponent_type=opponent_type,
        snapshot_epoch=snapshot_epoch,
    )
