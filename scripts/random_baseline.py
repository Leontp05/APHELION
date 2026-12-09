"""Phase 1: the random-policy baseline. Expect a mean built-in score of roughly -150 to -200."""
import gymnasium as gym
import numpy as np

env = gym.make("LunarLander-v3")
scores = []
for ep in range(20):
    obs, _ = env.reset(seed=ep)
    total, steps = 0.0, 0
    while True:
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        total += r
        steps += 1
        if term or trunc:
            break
    scores.append(total)
    print(f"episode {ep:2d}: score {total:+8.1f} in {steps} steps")
env.close()
print(f"\nmean score over 20 random episodes: {np.mean(scores):+.1f} (expect about -150 to -200)")
