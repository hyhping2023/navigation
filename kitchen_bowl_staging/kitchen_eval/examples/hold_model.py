"""Public-protocol wiring control. Hold the measured pose briefly and end the episode."""


def act(observation):
    if observation["step"] >= 2:
        return {"done": True}
    return {"joints": observation["joints"], "base_velocity": [0.0, 0.0, 0.0]}
