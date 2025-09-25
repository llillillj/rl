import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class PathFollowingEnv(gym.Env):
    """
    2D Path Following Task (nearest-point reward)
    - State: (x, y)
    - Action: MultiDiscrete([3, 3]) -> (dx, dy) ∈ {-0.1, 0.0, 0.1}
    - Goal: path 上の最近傍点に近づく
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps=200, path_type="sine"):
        super().__init__()
        self.max_steps = max_steps
        self.path_type = path_type

        self.observation_space = spaces.Box(low=-5, high=5, shape=(2,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([3, 3])

        self.reset()

    def _generate_path(self):
        t = np.linspace(0, 2*np.pi, self.max_steps)
        if self.path_type == "line":
            x = np.linspace(0, 2.0, self.max_steps)
            y = np.zeros_like(x)
        elif self.path_type == "sine":
            x = t
            y = np.sin(t)
        return np.stack([x, y], axis=1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.state = np.array([0.0, 0.0])
        self.path = self._generate_path()
        return self.state.astype(np.float32), {}

    def step(self, action):
        dx = (action[0] - 1) * 0.1
        dy = (action[1] - 1) * 0.1
        self.state += np.array([dx, dy])
        self.steps += 1

        dists = np.linalg.norm(self.path - self.state, axis=1)
        nearest_idx = np.argmin(dists)
        nearest_point = self.path[nearest_idx]
        dist = dists[nearest_idx]

        reward = -dist
        terminated = False
        truncated = self.steps >= self.max_steps

        return self.state.astype(np.float32), reward, terminated, truncated, {"nearest_point": nearest_point}


# ================== 学習とアニメーション ==================
if __name__ == "__main__":
    env = PathFollowingEnv(max_steps=300, path_type="sine")
    check_env(env)

    # 学習
    train_env = Monitor(PathFollowingEnv(max_steps=300, path_type="sine"))
    model = PPO("MlpPolicy", train_env, verbose=0)
    model.learn(total_timesteps=30_000)

    # 評価用: 1エピソードをシミュレーション
    obs, _ = env.reset()
    traj = [obs.copy()]
    for _ in range(env.max_steps):
        action, _ = model.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        traj.append(obs.copy())
        if terminated or truncated:
            break
    traj = np.array(traj)

    # アニメーション描画
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(env.path[:,0], env.path[:,1], "k--", label="target path")  # 経路
    agent_line, = ax.plot([], [], "r-", lw=2, label="agent trajectory")
    agent_point, = ax.plot([], [], "ro")
    ax.set_xlim(min(env.path[:,0]) - 0.5, max(env.path[:,0]) + 0.5)
    ax.set_ylim(min(env.path[:,1]) - 1.0, max(env.path[:,1]) + 1.0)
    ax.legend()

    def init():
        agent_line.set_data([], [])
        agent_point.set_data([], [])
        return agent_line, agent_point

    def update(frame):
        agent_point.set_data([traj[frame, 0]], [traj[frame, 1]])  # 修正済み
        return agent_point,


    ani = FuncAnimation(fig, update, frames=len(traj), init_func=init,
                        interval=50, blit=True, repeat=False)

    plt.show()
