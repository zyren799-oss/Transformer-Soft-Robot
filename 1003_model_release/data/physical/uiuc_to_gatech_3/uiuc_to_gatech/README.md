# UIUC to Gatech Dataset 

This folder contains reconstructed and transformed 3D centerline points for a continuum-arm validation dataset, and also includes the original image data and original 2D annotation data.

## What is in this folder

- `expData_newfolder.m`
  - MATLAB-ready dataset file in `expData(i)` struct format.
  - `expData(i).Lact` is the tendon actuation length (meters).
  - `expData(i).points` are transformed relative 3D points (centimeters), ready for modeling/validation.
  - Commented `% Point xx: [...]` blocks under each entry are raw reconstructed 3D points from camera logs (millimeters), kept for traceability.

- Group folders (`_123_90`, `_567_90`, `_91011_90`, `_parallel`)
  - Each group contains `manual_captures/.../annotation_reconstruction_.../reconstruction_log.txt` and related annotation files.
  - Group naming convention:
    - `_123_90`: disks 1, 2, 3 rotated by 90 degrees
    - `_567_90`: disks 5, 6, 7 rotated by 90 degrees
    - `_91011_90`: disks 9, 10, 11 rotated by 90 degrees
    - `_parallel`: parallel configuration baseline

## Typical use

In MATLAB:

```matlab
expData = expData_newfolder();
pts = expData(1).points;   % transformed points in cm
Lact = expData(1).Lact;    % actuation length in m
```

## Annotation files (detailed)

Inside each `annotation_reconstruction_...` folder:

- `cam0_annotation.json` / `cam1_annotation.json`
  - `timestamp`: annotation save time (Unix epoch, seconds).
  - `camera_id`: physical camera ID used for that view.
  - `image_path`: original image path at annotation time (historical source path).
  - `points`: ordered 2D keypoints in pixel coordinates `[[u0,v0], [u1,v1], ...]`.
  - `point_count`: number of keypoints in `points` (normally 11).
  - `valid`: whether the annotation is marked valid.

- `reconstruction_log.txt`
  - `[2D Points]`: the two camera-view 2D annotations used for triangulation.
  - `[3D Points]`: reconstructed 3D points before transform (mm).
  - `[Camera Positions]`: camera extrinsics summary used at reconstruction time.

- `reconstruction_log_transformed_cm.txt`
  - Transformed relative 3D points (cm), after applying rotation/axis mapping and origin shift.

### Important consistency rule

The point order is semantically consistent across `cam0_annotation.json`, `cam1_annotation.json`, and reconstructed 3D outputs (Point 00 to Point 10). Do not reorder points unless you update all paired files accordingly.


## Offline stereo line annotation (十次直线重复标定)

Run `./start_line_calibration.command` to open the local interactive annotation app. Select one image pair, annotate the same physical line in both views ten times, and export an offline 3D report and angular repeatability statistics. See [中文使用说明](offline_line_calibration/README_zh.md).

The current workflow supports a fresh 15-group end-effector orientation batch (expData 1–15), ten two-point annotations per group, angular clustering, preserved outlier records, and resumable progress. MATLAB source is left unchanged until annotation and review are complete.
