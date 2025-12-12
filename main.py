import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from itertools import product
import numpy as np
import os

# ----------------------------
# Custom reward wrapper
# ----------------------------
class RewardWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # bônus por subir montanha
        reward += max(0, obs[0] - (-0.5)) * 5

        # IMPORTANTE: retornar os 5 valores originais
        return obs, reward, terminated, truncated, info


# ----------------------------
# Hiperparâmetros para Grid Search
# ----------------------------
param_grid = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "n_steps": [2048, 4096],
    "batch_size": [128, 256],
    "gamma": [0.98, 0.99, 0.995],
    "n_epochs": [5, 10],
}

param_names = list(param_grid.keys())
param_values = list(param_grid.values())
grid_combinations = list(product(*param_values))

print(f"Total de combinações: {len(grid_combinations)}\n")


# ----------------------------
# Função de avaliação corrigida
# ----------------------------
def evaluate_model(model, vec_env, episodes=5):
    rewards = []
    env = vec_env

    for _ in range(episodes):
        obs = env.reset()
        done = False
        total_r = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_r += reward
            done = done.any()  # VecEnv = array
        rewards.append(total_r)
    return float(np.mean(rewards))


# ----------------------------
# Grid Search
# ----------------------------
best_reward = -999
best_params = None
best_model_path = "best_grid_ppo.zip"

os.makedirs("grid_models", exist_ok=True)

for combo in grid_combinations:
    params = dict(zip(param_names, combo))
    print("\n===================================")
    print(" Testando:", params)
    print("===================================\n")

    env = make_vec_env(lambda: RewardWrapper(gym.make("MountainCar-v0")), n_envs=4)
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=5.0)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=params["learning_rate"],
        n_steps=params["n_steps"],
        batch_size=params["batch_size"],
        n_epochs=params["n_epochs"],
        gamma=params["gamma"],
        verbose=0
    )

    model.learn(total_timesteps=25000)

    mean_reward = evaluate_model(model, env)
    print(f" Score médio: {mean_reward}")

    if mean_reward > best_reward:
        best_reward = mean_reward
        best_params = params
        model.save(best_model_path)

    env.close()


print("\n\n========== RESULTADO FINAL ==========")
print("Melhor recompensa:", best_reward)
print("Melhores parâmetros:", best_params)
print("Modelo salvo em:", best_model_path)
print("=====================================\n")


# ----------------------------
# Criando múltiplos ambientes paralelos com BEST PARAMS
# ----------------------------
n_envs = 8
env = make_vec_env(lambda: RewardWrapper(gym.make("MountainCar-v0")), n_envs=n_envs)
env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=5.0)

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=best_params["learning_rate"],
    n_steps=best_params["n_steps"],
    batch_size=best_params["batch_size"],
    n_epochs=best_params["n_epochs"],
    gamma=best_params["gamma"],
    verbose=1,
)

# ----------------------------
# Treinamento final
# ----------------------------
model.learn(total_timesteps=1_000_000)
model.save("ppo_mountaincar")
env.save("vecnormalize_stats.pkl")

print("===== TREINAMENTO FINALIZADO =====")


# ----------------------------
# Teste e renderização
# ----------------------------
import gymnasium as gym
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3 import PPO

model = PPO.load("ppo_mountaincar")

test_env = DummyVecEnv([lambda: gym.make("MountainCar-v0", render_mode="human")])
test_env = VecNormalize.load("vecnormalize_stats.pkl", test_env)
test_env.norm_obs = True
test_env.training = False
test_env.norm_reward = False

obs = test_env.reset()

for _ in range(2000):
    action, _ = model.predict(obs, deterministic=True)
    obs, rewards, dones, infos = test_env.step(action)
    if dones.any():
        obs = test_env.reset()

test_env.close()
