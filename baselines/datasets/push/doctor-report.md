# Dataset doctor report

**Score 95/100: 0 errors, 2 warnings, 1 info.**

| Report | |
| --- | --- |
| Dataset | `outputs/benchtop/reference/push` |
| Format | LeRobotDataset v3.0, robot `so_follower` |
| Size | 30 episodes, 4,861 frames at 30 fps |
| Checked by | benchtop-data 0.1.0.dev0 |

## Checks

| Check | Name | Status | Weight | Points lost |
| --- | --- | --- | ---: | ---: |
| D1 | Schema and features | ✓ passed | 20 | 0.0 |
| D2 | FPS and timestamps | ✓ passed | 15 | 0.0 |
| D3 | Episode length outliers | ✓ passed | 10 | 0.0 |
| D4 | Idle frames | ✓ passed | 10 | 0.0 |
| D5 | Joint limits and units | ✓ passed | 20 | 0.0 |
| D6 | Action–state lag | ▲ warned | 15 | 1.9 |
| D7 | Action smoothness | ✓ passed | 10 | 0.0 |
| D8 | Gripper chatter | ✓ passed | 10 | 0.0 |
| D9 | Success labels | ✓ passed | 15 | 0.0 |
| D10 | Strategy consistency | ▲ warned | 10 | 2.9 |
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

### D6 · The state trails the action by more than 5 frames

**▲ warning** · episodes 3, 26 (2)

In episodes 3 and 26 the measured joints follow the commands 6.2 frames (206 ms) late (median; the longest is 6.7 frames). A position-controlled arm follows within 0 to 5 frames (167 ms), so the columns are probably shifted against each other, and a policy would learn commands that take effect too late.

**Fix.** if a conversion or merge shifted the action column, realign it with the state; if the arm really is this slow, check the follower's connection and its position gain before recording more.

[About D6](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d6--actionstate-lag--d6-)

### D10 · Episodes follow 3 different strategies

**▲ warning** · episodes 1–4, 6, 7, 16, 17, 19–22, 24, 26 (14)

Compared by dynamic time warping, the shapes of the arm paths (action) of all 30 episodes fall into 3 well-separated groups of 16, 5 and 3 episodes (6 more episodes fit none of them). The closest episodes of different groups are 2.6 times further apart than neighbouring episodes usually are (34.8° per point against 13.4°). The first group (typical episode 12) is episodes 0, 5, 8, 9, 10, 11, 12, 13, … (16 in total). The second group (typical episode 7) is episodes 6, 7, 16, 17 and 19. The third group (typical episode 2) is episodes 2, 4 and 22. The typical paths of the two largest groups bend apart most in wrist_roll.pos, by up to 79.8°. A policy that represents one way of acting may average the strategies into a path that follows neither.

**Fix.** watch the typical episodes (12, 7 and 2). If only one strategy is intended, re-record or delete the others; to keep only the largest group: lerobot-edit-dataset --repo_id local/push --root outputs/benchtop/reference/push --operation.type delete_episodes --operation.episode_indices "[1, 2, 3, 4, 6, 7, 16, 17, 19, 20, 21, 22, 24, 26]". If several are intended (going round an obstacle either way, say), keep them, record enough of each, and train a policy that can represent several modes, such as Diffusion Policy or ACT with its variational encoder. Groups can also come from objects placed in a few separate spots (see D11).

[About D10](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d10--strategy-consistency--d10-)

### D13 · Could not measure where the front camera points

**• info** · the whole dataset

Only 1 episode of 30 share enough background features with episode 0 to measure the front camera's pose (at least 12 must agree, spread over at least 25% of the picture). The background may be too plain or too dark, or the camera moves with the arm.

**Fix.** if the camera rides on the arm, add a word of its name to DoctorConfig.camera.arm_mounted; otherwise check that the scene has some texture.

[About D13](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d13--camera-stability--d13-)
