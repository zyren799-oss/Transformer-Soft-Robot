# Continuum-arm validation dataset — with tip directions

Prepared: 2026-09-27

## Included supporting records

- `METHOD_AND_LIMITATIONS.md`: measurement procedure and practical limitations.
- `measurement_details/click_annotations.html`: offline view of the actual tip clicks; expand an attempt and trial.
- `measurement_details/dataset_index.json`: MATLAB-index mapping and release status.
- `measurement_details/calibration_parameters.json`: numerical camera parameters and coordinate conventions.
- `measurement_details/expData_XX/`: original camera images, historical centerline annotations, and submitted tip-direction attempts. Only attempts marked `included_in_released_matlab: true` generated the released directions.

Keep the extracted folder structure intact to view image overlays. No annotation program or Python environment is included.

## Files and use

`expData_newfolder.m` is a self-contained MATLAB function. No Python, image files, calibration software, or additional MATLAB toolboxes are required to load the data.

Place the file on the MATLAB path and run:

```matlab
expData = expData_newfolder();
P = expData(1).points;          % 11-by-3, centimeters
L = expData(1).Lact;            % meters
d = expData(1).tipDirection;    % 1-by-3 unit direction vector
valid = arrayfun(@(s) all(isfinite(s.tipDirection)), expData);
withDirection = expData(valid);
```

## Contents

All 20 original position datasets and their original indices are retained:

- 1–5: disks 1, 2, 3 rotated by 90 degrees (`123_90`).
- 6–10: disks 5, 6, 7 rotated by 90 degrees (`567_90`).
- 11–15: disks 9, 10, 11 rotated by 90 degrees (`91011_90`).
- 16–20: parallel baseline configuration.

Within each configuration, `Lact` is 0.010, 0.015, 0.020, 0.025, and 0.030 meters, respectively.

Tip directions are supplied for 12 entries: **1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15**.
Entries **2, 7, 12** have their directions withheld pending review. Directions for **16–20** were not measured. These eight entries use `[NaN NaN NaN]`; their position data remain available. NaN must not be interpreted as a zero direction.

## Coordinates and units

- `points` contains ordered centerline positions, in centimeters, relative to the first point in each dataset.
- `tipDirection` is a dimensionless unit row vector `[dx dy dz]`, pointing from the proximal side toward the distal tip, expressed in exactly the same manipulator axes as `points`.
- The existing axis convention maps the original Camera 1 coordinates as `X_manip = -Z_cam1`, `Y_manip = X_cam1`, `Z_manip = Y_cam1`. This preserves the original dataset's axis convention, including handedness.
- Directions were reconstructed in Camera 2 coordinates, mapped back to Camera 1 using the historical calibration convention, then mapped to the above manipulator axes and normalized. No translation or unit conversion applies to a unit direction.
- The vector describes the tip-axis direction, not Euler angles or a full orientation matrix; rotation about this axis is not measured.

## Direction estimation

For each supplied direction, six repeated two-point annotations per camera were used. Directions were grouped by complete-linkage clustering with an 8-degree maximum within-cluster pairwise angle. A strict majority (at least four of six) was required; observations with unresolved direction sign were excluded. The retained unit vectors were averaged and normalized. For the 12 entries in this release, all six observations per entry were retained.

This procedure assesses annotation repeatability, not absolute orientation accuracy. Position and actuation values are unchanged from the original dataset. Each direction is placed directly after its corresponding `points` array.

Numeric values and unit-vector norms were checked against the source dataset. MATLAB execution was not tested on the preparing machine.
