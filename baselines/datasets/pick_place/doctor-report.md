# Dataset doctor report

**Score 100/100: 0 errors, 0 warnings, 1 info.**

| Report | |
| --- | --- |
| Dataset | `outputs/benchtop/reference/pick_place` |
| Format | LeRobotDataset v3.0, robot `so_follower` |
| Size | 30 episodes, 7,796 frames at 30 fps |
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
| D10 | Strategy consistency | ✓ passed | 10 | 0.0 |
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

### D13 · Could not measure where the front camera points

**• info** · the whole dataset

Only 2 episodes of 30 share enough background features with episode 0 to measure the front camera's pose (at least 12 must agree, spread over at least 25% of the picture). The background may be too plain or too dark, or the camera moves with the arm.

**Fix.** if the camera rides on the arm, add a word of its name to DoctorConfig.camera.arm_mounted; otherwise check that the scene has some texture.

[About D13](https://github.com/StardustModulator/benchtop-lab/blob/main/docs/reference/dataset-doctor.md#d13--camera-stability--d13-)
