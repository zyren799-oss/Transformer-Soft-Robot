# Method and limitations

## Tip direction measurement

For each configuration, the raw stereo image pair was matched to the source dataset by its recorded timestamp; the 11 reconstructed backbone points were also checked. In each camera image, two points were manually selected on the same physical tip line, in proximal-to-distal order. Endpoints across views need not be point correspondences. The camera intrinsics and distortion coefficients were used to undistort these image points. Each image line defines a plane through that camera; the intersection of the two planes gives the spatial line. Click order selects the directed orientation.

Existing camera calibration was used; camera parameters were not re-estimated. Each group has six retained trial records, except original group 5, which has five. Complete-linkage clustering uses directed angular distances, with an 8-degree maximum within-cluster pairwise angle. A strict majority is required (4/6 or 3/5). The unit vectors of the largest qualifying cluster are averaged and normalized. Trials with inconsistent direction signs between views are excluded from the final mean. All 22 released groups satisfy this criterion. Group 5 retains current trials 3, 4 and 5. Detailed JSON files identify the kept/excluded trial numbers for every group. Previously deleted records, if present in session history, are not used.

## Base coordinates

The source 3D coordinates use Camera 1. The user-defined base axes are:

```
X_base = X_camera1
Y_base = -Z_camera1
Z_base = Y_camera1
R = [1 0 0; 0 0 -1; 0 1 0]
p_base = R * (p_camera1 - origin_camera1)
v_base = R * v_camera1
```

These formulas use column vectors; MATLAB stores each point/vector in a row. Each configuration's origin is its first backbone point. Backbone points and rope endpoints are rotated and translated. Tip directions, force directions and force vectors are rotated only. Position units remain mm, force units remain N. Missing second-force information remains empty. This is a user-defined axis convention with a per-configuration measured origin, not an independently fitted base-pose calibration. Per-group origins are provided in the base JSON.

## Limitations

Short pixel spans amplify manual clicking errors. Nearly parallel back-projection planes make spatial direction estimates poorly conditioned; clustering does not remove systematic camera-calibration errors or guarantee accuracy. Two clicked points exactly determine an image line, so a near-zero line-fit residual is not an accuracy check. Angular standard deviation, variance and RMS quantify repeatability relative to the mean, not error against a ground-truth direction. Selecting a dominant cluster can conceal other plausible directions; original records and excluded trials are retained for inspection.

The base origin inherits the first backbone point's measurement error. The specified axis mapping assumes the desired base axes align with these camera axes; any physical misalignment remains uncorrected. The tip direction measures one axis only, not a full three-axis orientation or roll angle.

In the preview, arrow lengths are fixed for visibility and do not represent measured segment length or force magnitude. Tip arrows are placed at the last backbone point. Force arrows are placed at the first recorded rope endpoint, which is not asserted to be the exact force application point.

Validation checked the zero base origin, inverse coordinate transforms, preserved segment lengths and force magnitudes, unit tip directions, unchanged pairwise angles and unchanged clustering membership.
