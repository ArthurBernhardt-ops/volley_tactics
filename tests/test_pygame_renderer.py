from __future__ import annotations

import pytest

from volleyball_rl.environment import parallel_env
from volleyball_rl.geometry import Team


def test_pygame_renderer_headless_smoke(monkeypatch) -> None:
    pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from volleyball_rl.rendering import PygameRenderer

    env = parallel_env(max_cycles=2)
    env.reset(seed=707)
    renderer = PygameRenderer(pixels_per_unit=12, fps=1000)
    renderer.draw(env, {Team.A: (), Team.B: ()})
    assert renderer.poll()
    renderer.close()
    env.close()
