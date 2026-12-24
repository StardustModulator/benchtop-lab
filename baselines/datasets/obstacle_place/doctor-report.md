# Dataset doctor report

**Score 97/100: 0 errors, 1 warning, 4 info.**

| Report | |
| --- | --- |
| Dataset | `outputs/benchtop/reference/obstacle_place` |
| Format | LeRobotDataset v3.0, robot `so_follower` |
| Size | 30 episodes, 8,716 frames at 30 fps |
| Checked by | benchtop-data 0.1.0.dev0 |

## Checks

| Check | Name | Status | Weight | Points lost |
| --- | --- | --- | ---: | ---: |
| D1 | Schema and features | ✓ passed | 20 | 0.0 |
| D2 | FPS and timestamps | ✓ passed | 15 | 0.0 |
| D3 | Episode length outliers | ✓ passed | 10 | 0.0 |
| D4 | Idle frames | ✓ passed | 10 | 0.0 |
| D5 | Joint limits and units | ✓ passed | 20 | 0.0 |
| D6 | Action–state lag | ✓ passed | 15 | 0.0 |
| D7 | Action smoothness | ✓ passed | 10 | 0.0 |
| D8 | Gripper chatter | ✓ passed | 10 | 0.0 |
| D9 | Success labels | ✓ passed | 15 | 0.0 |
| D10 | Strategy consistency | ▲ warned | 10 | 3.0 |
| D11 | Workspace coverage | ✓ passed | 10 | 0.0 |
| D12 | Start-pose diversity | ✓ passed | 5 | 0.0 |
| D13 | Camera stability | ✓ passed | 10 | 0.0 |
| D14 | Exposure and blur | ✓ passed | 10 | 0.0 |
| D15 | Frozen frames | ✓ passed | 10 | 0.0 |
| D16 | Statistics sanity | ✓ passed | 10 | 0.0 |
| D17 | Calibration fingerprint | ✓ passed | 10 | 0.0 |

![Bar chart of the points of the 100 that each check cost, with its status: the same numbers as the Points lost column of the checks table.](doctor-points.svg)

*Points lost per check*

## Findings

### D10 · Episodes follow 2 different strategies

**▲ warning** · episodes 1, 3, 5, 7, 8, 11, 12, 15, 16, 18, 20, 22, 25, 27, 29 (15)

Compared by dynamic time warping, the shapes of the arm paths (action) of all 30 episodes fall into 2 well-separated groups of 15 and 15 episodes. The closest episodes of different groups are 3.8 times further apart than neighbouring episodes usually are (27.3° per point against 7.3°). The first group (typical episode 13) is episodes 0, 2, 4, 6, 9, 10, 13, 14, … (15 in total). The second group (typical episode 29) is episodes 1, 3, 5, 7, 8, 11, 12, 15, … (15 in total). The typical paths of the two largest groups bend apart most in shoulder_pan.pos, by up to 88.9°. A policy that represents one way of acting may average the strategies into a path that follows neither.

**Fix.** watch the typical episodes (13 and 29). If only one strategy is intended, re-record or delete the others; to keep only the largest group: lerobot-edit-dataset --repo_id local/obstacle_place --root outputs/benchtop/reference/obstacle_place --operation.type delete_episodes --operation.episode_indices "[1, 3, 5, 7, 8, 11, 12, 15, 16, 18, 20, 22, 25, 27, 29]". If several are intended (going round an obstacle either way, say), keep them, record enough of each, and train a policy that can represent several modes, such as Diffusion Policy or ACT with its variational encoder. Groups can also come from objects placed in a few separate spots (see D11).

[About D10](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d10--strategy-consistency--d10-)

### D11 · Where the cube starts

**• info** · the whole dataset

The cube's 30 start positions (from observation.environment_state) span x 0.136–0.168 m, y −0.062 to 0.051 m, and fall in 7 of the 9 cells of a 3×3 grid over that rectangle (starts per cell, rows by increasing x: 2 0 0 | 6 3 6 | 8 2 3). Without the area the starts should cover, the doctor cannot tell whether part of it is missing.

**Fix.** give the intended area to check for gaps: DoctorConfig.coverage.area (a Rectangle, or a Sector like the simulated tasks' workspaces), or the workspace field of the annotations file.

[About D11](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d11--workspace-coverage--d11-)

### D11 · Where the wall starts

**• info** · the whole dataset

The wall's 30 start positions (from observation.environment_state) span x 0.192–0.228 m, y −0.088 to 0.071 m, and fall in 7 of the 9 cells of a 3×3 grid over that rectangle (starts per cell, rows by increasing x: 2 0 0 | 6 3 6 | 6 5 2). Without the area the starts should cover, the doctor cannot tell whether part of it is missing.

**Fix.** give the intended area to check for gaps: DoctorConfig.coverage.area (a Rectangle, or a Sector like the simulated tasks' workspaces), or the workspace field of the annotations file.

[About D11](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d11--workspace-coverage--d11-)

### D11 · Where the goal starts

**• info** · the whole dataset

The goal's 30 start positions (from observation.environment_state) span x 0.251–0.289 m, y −0.114 to 0.093 m, and fall in 7 of the 9 cells of a 3×3 grid over that rectangle (starts per cell, rows by increasing x: 4 0 0 | 5 2 7 | 6 5 1). Without the area the starts should cover, the doctor cannot tell whether part of it is missing.

**Fix.** give the intended area to check for gaps: DoctorConfig.coverage.area (a Rectangle, or a Sector like the simulated tasks' workspaces), or the workspace field of the annotations file.

[About D11](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d11--workspace-coverage--d11-)

### D13 · Could not measure where the front camera points

**• info** · the whole dataset

Only 1 episode of 30 share enough background features with episode 0 to measure the front camera's pose (at least 12 must agree, spread over at least 25% of the picture). The background may be too plain or too dark, or the camera moves with the arm.

**Fix.** if the camera rides on the arm, add a word of its name to DoctorConfig.camera.arm_mounted; otherwise check that the scene has some texture.

[About D13](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d13--camera-stability--d13-)
