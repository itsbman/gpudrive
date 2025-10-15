import torch
import dataclasses
import mediapy
import numpy as np
from huggingface_hub import PyTorchModelHubMixin
from huggingface_hub import ModelCard
from gpudrive.networks.late_fusion import NeuralNet
import json
import os
from pathlib import Path
import pickle
from tqdm import tqdm

from gpudrive.env.config import EnvConfig
from gpudrive.env.env_torch import GPUDriveTorchEnv
from gpudrive.visualize.utils import img_from_fig
from gpudrive.env.dataset import SceneDataLoader
from gpudrive.utils.config import load_config

# Set working directory to the base directory 'gpudrive'
working_dir = Path.cwd()
while working_dir.name != 'gpudrive':
    working_dir = working_dir.parent
    if working_dir == Path.home():
        raise FileNotFoundError("Base directory 'gpudrive' not found")
os.chdir(working_dir)

max_agents = 1
num_envs = 4
device = "cpu" # cpu just because we're in a notebook
split = 'test14-hard'

train_loader = SceneDataLoader(
    # root='../../data/processed/examples',
    root=f'/media/abi/abi_ssd/nuplan/nuplan_gpudrive/{split}',
    # root='data/processed/examples/nuplan',
    file_prefix="nuPlan",
    batch_size=num_envs,
    dataset_size=50000,
    sample_with_replacement=False,
)

# Set params
env_config = EnvConfig(dynamics_model="bicycle", norm_obs=False)


# Make env
env = GPUDriveTorchEnv(
    config=env_config,
    data_loader=train_loader,
    # max_cont_agents=config.max_controlled_agents,
    max_cont_agents=1,
    device=device,
)

goals = {}
chunk = 0
counter = 0
for data in tqdm(env.data_iterator):
    env.swap_data_batch(data)
    obs = env.reset()
    
    for i, fname in enumerate(data):
        counter += 1        
        with open(fname, "rb") as f:
            scene_data = json.load(f)
        
        # result = next((d for d in scene_data["objects"] if d.get("is_sdc") == True), None)
        
        env_ego_goal = obs[i][0][3:5].numpy()
        
        if scene_data["scenario_id"] in goals.keys():
            print('found duplicate')
        
        goal = {
            scene_data["scenario_id"]:
                {
                "log_name": scene_data["metadata"]["log_name"],
                "sdc_goal": env_ego_goal
                }
        }
        
        goals.update(goal)
        if counter >= 3000:
            with open(f'nuplan_{split}_goals_{chunk}.pkl', 'wb') as f:
                pickle.dump(goals, f)
                print(f"saved {len(goals.keys())} goals")
            counter = 0
            goals = {}
            chunk += 1
    
with open(f'nuplan_{split}_goals_last.pkl', 'wb') as f:
    pickle.dump(goals, f)
    
    
    
    


