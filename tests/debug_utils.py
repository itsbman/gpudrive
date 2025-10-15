import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
# from project_src.feature_builders.utils.feature_utils import MAP_TYPE


# colors = {
#     "crosswalk": "#FFD700",   # gold
#     "lane": "#00BFFF",        # deepskyblue
#     "road_line": "#FFFFFF",   # white
#     "road_edge": "#FF4500"    # orangered
# }

colors = {
    4: "#FFD700",   # gold
    3: "#00BFFF",   # deepskyblue
    2: "#000000",   # black
    1: "#FF4500"    # orangered
}

def get_endpoints(x, y, length, yaw):
    """Compute the start and end points of a road segment."""
    center = np.array([x, y])
    start = center - np.array([length * np.cos(yaw), length * np.sin(yaw)])
    end = center + np.array([length * np.cos(yaw), length * np.sin(yaw)])
    return start, end

def get_corners_polygon(x, y, length, width, orientation):
    """Calculate the four corners of a speed bump (can be any) polygon."""
    # Compute the direction vectors based on orientation
    # print(length)
    c = np.cos(orientation)
    s = np.sin(orientation)
    u = np.array((c, s))  # Unit vector along the orientation
    ut = np.array((-s, c))  # Unit vector perpendicular to the orientation

    # Center point of the speed bump
    pt = np.array([x, y])

    # corners
    tl = pt + (length) * u - (width) * ut
    tr = pt + (length) * u + (width) * ut
    br = pt - (length) * u + (width) * ut
    bl = pt - (length) * u - (width) * ut

    return [tl.tolist(), tr.tolist(), br.tolist(), bl.tolist()]

def plot_road_observation(road_observation, ax=None):
    for r in road_observation:
        pos = r[:2].numpy()
        length = r[2].numpy()
        yaw = r[5].numpy()
        rtype = int(r[6:].nonzero())
        if rtype == 4:
            width = r[3].numpy()
            points = get_corners_polygon(pos[0], pos[1], length, width, yaw)
            points.append(points[0])
            points = np.array(points)
            ax.plot(points[:, 0], points[:, 1], color=colors[rtype], linewidth=0.5)
        
        elif rtype == 0:
            continue
        
        else:
            start, end = get_endpoints(pos[0], pos[1], length, yaw)
            ax.scatter(pos[0], pos[1], color=colors[rtype], s=2)
            ax.plot([start[0], end[0]], [start[1], end[1]], color=colors[rtype], ms=2, linewidth=0.5)
    # plt.savefig('processed_observation.png', dpi=200)
    return ax


def plot_bbox(center, length, width, orientation, ax=None):
    """
    Plot a bounding box with orientation arrow.

    Parameters
    ----------
    center : tuple (x, y)
        Center of the box.
    length : float
        Length of the box (along orientation).
    width : float
        Width of the box (perpendicular to orientation).
    orientation : float
        Orientation angle in radians (0 = x-axis).
    ax : matplotlib axis, optional
        If provided, plot on this axis.
    """
    cx, cy = center[0], center[1]

    # Half-dimensions
    hl = length / 2.0
    hw = width / 2.0

    # Rectangle corners (before rotation, centered at origin)
    corners = np.array([
        [ hl,  hw],
        [ hl, -hw],
        [-hl, -hw],
        [-hl,  hw]
    ])

    # Rotation matrix
    R = np.array([
        [np.cos(orientation), -np.sin(orientation)],
        [np.sin(orientation),  np.cos(orientation)]
    ])

    # Rotate + translate
    rotated = corners @ R.T + np.array(center)

    # Close the polygon for plotting
    rotated_closed = np.vstack([rotated, rotated[0]])

    # Orientation line (from center out to the "front edge")
    orient_vec = np.array([np.cos(orientation), np.sin(orientation)]) * hl
    line_end = np.array(center) + orient_vec

    # Plot
    if ax is None:
        fig, ax = plt.subplots()

    ax.plot(rotated_closed[:,0], rotated_closed[:,1], 'b-', linewidth=1)
    ax.plot([cx, line_end[0]], [cy, line_end[1]], 'r-', linewidth=1)  # orientation line
    # ax.scatter(cx, cy, c='r', s=30, zorder=5)  # center point

    ax.set_aspect('equal', 'box')
    return ax

def plot_observation(map_obs, agent_obs, fname='default.png'):
    fig, ax = plt.subplots()
    ax = plot_road_observation(map_obs, ax)
    for agent in agent_obs:
        agent = agent.numpy()
        ax = plot_bbox(agent[1:3], agent[4], agent[5], agent[3], ax)
        
    plt.savefig(fname, dpi=200)
    
    
def plot_observation_as_hmap(obs, shape=None, ax=None, title="Vector Heatmap",
                        cmap="viridis", grid=False, vmin=None, vmax=None, fname='default.png'):
    vec = obs.numpy()
    n = len(vec)

    # Pick shape automatically if not provided
    if shape is None:
        # Factorization trick: pick near-square
        for rows in range(int(np.sqrt(n)), 0, -1):
            if n % rows == 0:
                cols = n // rows
                break
        shape = (rows, cols)
    
    rows, cols = shape
    if rows * cols != n:
        raise ValueError(f"Cannot reshape vector of length {n} into {shape}")

    grid_data = vec.reshape(rows, cols)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    sns.heatmap(grid_data, ax=ax, cmap="seismic", center=0, square=True,
                linewidths=0.5 if grid else 0,
                linecolor="black" if grid else None,
                cbar=True, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    print('saving figure...')
    plt.savefig(fname, dpi=200)
    
def plot_action_prob_hist(logits, label='waymo'):
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    argmax_probs = probs.max(axis=1)
    plt.hist(argmax_probs, bins=30, alpha=0.5, label=label)
    plt.savefig('logits_hist_waymo.png', dpi=200)