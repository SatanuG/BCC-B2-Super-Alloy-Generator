import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from reward_calculator import Reward
from processing_for_thermocalc import process
import matplotlib.pyplot as plt


def get_reward(ip_path) -> list:
    df = process(ip_path)
    master_comp_list = df["master_composition"].to_list()
    rewards = []

    for master_comp in master_comp_list:
        comp_reward = Reward(master_comp)
        comp_reward.sparks_hhi_value()
        rewards.append(comp_reward.reward)

    rewards = [None if r == -float("inf") else r for r in rewards]
    invalid = rewards.count(None)
    print(f"Invalid samples: {invalid}")
    rewards = [r for r in rewards if r is not None]
    return rewards


if __name__ == "__main__":
    samples_rl_path = "data/rlaf/output_samples/pair_samples_rl.csv"
    samples_sft_path = "data/sft_op/pair_samples_sft.csv"

    reward_rl = get_reward(samples_rl_path)
    reward_sft = get_reward(samples_sft_path)

    plt.figure(figsize=(20, 10))
    plt.hist(reward_rl, bins=10, alpha=0.5, label="Reward after RL")
    plt.xlabel("Reward")
    plt.ylabel("Frequency")
    plt.title("Distribution of reward for RL-trained model samples.")
    plt.legend()
    plt.show()

    plt.figure(figsize=(20, 10))
    plt.hist(reward_sft, bins=10, alpha=0.5, label="Reward after SFT")
    plt.xlabel("Reward")
    plt.ylabel("Frequency")
    plt.title("Distribution of reward for SFT-trained model samples.")
    plt.legend()
    plt.show()
