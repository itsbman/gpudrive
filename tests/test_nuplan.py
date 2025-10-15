import os
from pathlib import Path
import mediapy
from tqdm import tqdm
import torch

from huggingface_hub import PyTorchModelHubMixin
from huggingface_hub import ModelCard
from gpudrive.networks.late_fusion import NeuralNet

# Set working directory to the base directory 'gpudrive'
working_dir = Path.cwd()
while working_dir.name != 'gpudrive':
    working_dir = working_dir.parent
    if working_dir == Path.home():
        raise FileNotFoundError("Base directory 'gpudrive' not found")
os.chdir(working_dir)

from gpudrive.env.config import EnvConfig, SceneConfig
from gpudrive.env.env_torch import GPUDriveTorchEnv
from gpudrive.visualize.utils import img_from_fig
from gpudrive.env.dataset import SceneDataLoader

DYNAMICS_MODEL = "bicycle" # "delta_local" / "state" / "classic"
DATA_PATH = "data/processed/examples/nuplan" # Your data path
MAX_NUM_OBJECTS = 1
NUM_ENVS = 1

sim_agent = NeuralNet.from_pretrained("daphne-cornelisse/policy_S10_000_02_27")
sim_agent.to("cuda")
sim_agent.eval()
print(f"sim agent action dim: {sim_agent.action_dim}")

# Configs
env_config = EnvConfig(dynamics_model=DYNAMICS_MODEL, norm_obs=True)

# Make dataloader
data_loader = SceneDataLoader(
    root="data/processed/examples/nuplan", # Path to the dataset
    # root="data/processed/examples", # Path to the dataset
    batch_size=NUM_ENVS, # Batch size, you want this to be equal to the number of worlds (envs) so that every world receives a different scene
    dataset_size=NUM_ENVS, # Total number of different scenes we want to use
    sample_with_replacement=False, 
    file_prefix="nuPlan",
    # file_prefix="tfrecord",
    seed=42, 
    shuffle=True,   
)

# Make environment
env = GPUDriveTorchEnv(
    config=env_config,
    data_loader=data_loader,
    max_cont_agents=MAX_NUM_OBJECTS, # Maximum number of agents to control per scenario
    device="cuda", 
    # action_type="continuous" # "continuous" or "discrete"
)

control_mask = env.cont_agent_mask
# control_mask = None
# Reset environment
next_obs = env.reset()
expert_actions, _, _, _ = env.get_expert_actions()

done_envs = []

frames = {f"env_{i}": [] for i in range(NUM_ENVS)}

# Step through the scene
for t in tqdm(range(env.episode_len)):

    masked_obs = next_obs[control_mask].to("cuda")
    action, _, _, _ = sim_agent(
        masked_obs, deterministic=True
    )
    action_template = torch.zeros(
        (NUM_ENVS, 64), dtype=torch.int64, device="cuda"
    )
    
    action_template[control_mask] = action.to("cuda")
    
    env.step_dynamics(action_template)
    
    dones = env.get_dones()
    
    # Render the scenes
    env_indices = [i for i in range(NUM_ENVS) if i not in done_envs]
    figs = env.vis.plot_simulator_state(
        env_indices=env_indices,
        time_steps=[t]*NUM_ENVS,
        zoom_radius=100,
        #center_agent_indices=[0]*NUM_ENVS,
    )
    for i, env_id in enumerate(env_indices):
        frames[f"env_{env_id}"].append(img_from_fig(figs[i])) 
    
    # Check if done
    for env_id in range(NUM_ENVS):
        if dones[env_id].all():
            done_envs.append(env_id)

for k, v in frames.items():
    mediapy.write_video(f'nuplan_expert_{k}.gif', v, fps=15, codec='gif')