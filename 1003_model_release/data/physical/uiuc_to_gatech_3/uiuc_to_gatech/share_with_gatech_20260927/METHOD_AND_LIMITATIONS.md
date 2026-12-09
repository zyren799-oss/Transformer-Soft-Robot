# Measurement procedure and limitations

## How the measurements were made

The existing dataset contains 11 ordered centerline points per configuration, manually annotated in both camera images and reconstructed in 3D. The original annotations and raw reconstructed points are included for reference. The released MATLAB position arrays remain unchanged.

Tip direction was measured separately using the same fixed image pair. In each view, the operator clicked two points on the visible terminal axis: point 1 toward the arm body, point 2 toward the distal tip. Each released direction uses six repeated annotations. Clicks are stored as floating-point coordinates in the original 1920 × 1080 images (top-left origin; horizontal u, vertical v), even when the display is zoomed. View 0 is physical Camera 3; view 1 is physical Camera 2.

Camera intrinsics and distortion parameters were already available; they were not recalibrated in this procedure. Click coordinates were undistorted. Each image line and its camera center define a 3D plane; the two planes were expressed in Camera 2 coordinates and intersected to obtain a spatial line. Corresponding physical endpoints across views were not required. Click order was used to assign the proximal-to-distal sign.

The six unit directions were clustered using directed angular distance and complete linkage: all pairwise angles within a cluster must be at most 8°. A strict majority, at least four of six, was required. The retained unit vectors were averaged and normalized, then transformed to the existing manipulator axes used by `points`. All six trials were retained for each of the 12 directions in this release. No directions are supplied for entries 2, 7, 12; the parallel entries 16–20 were not annotated for direction.

## What can go wrong

- **Short projected segments:** a subpixel or one-pixel shift can change the fitted image-line angle substantially. Display magnification does not add image information.
- **Unfavorable stereo geometry:** when the two back-projection planes are nearly parallel, their intersection direction is very sensitive to small annotation errors. For example, in an unexported attempt for entry 2, endpoint changes of approximately 0.4–1.1 pixels produced a 44.9° direction change; the plane angles were about 4.6–5.6°. Repeating clicks alone cannot resolve this geometric weakness.
- **Feature selection:** curved sections, occlusion, and selecting different edges or physical axes across views can introduce bias. A longer segment helps only if it still represents the same straight terminal axis.
- **Calibration and sign ambiguity:** calibration errors can bias the reconstruction. Opposite sign indications from the two views do not prove an operator error. Later records flag such trials as sign-uncertain and exclude them from the final directed mean; their preview direction is provisional. Some earlier records predate the explicit sign-consistency field.
- **Repeatability is not accuracy:** clustering removes inconsistent results but does not establish ground-truth accuracy. Retained-only variation can underestimate total uncertainty. Keep raw trials and exclusions when reporting uncertainty. A two-point line-fit residual near zero is inevitable and is not evidence of accuracy.

The stored rotation convention was checked against historical camera-position logs. Across 220 historical centerline correspondences, the combined-view median reprojection residual using that convention was approximately 8.74 pixels; this includes annotation/calibration effects and is not a new camera-calibration accuracy estimate. The supplied directions therefore should be treated as experimental estimates. A direction vector also does not measure rotation about the tip axis.

## Supporting records

Open `measurement_details/click_annotations.html` to inspect the actual tip clicks over the original images. `dataset_index.json` maps records to MATLAB indices. Each attempt JSON preserves all submitted clicks, per-trial 3D results and warnings, camera parameters, and whether that attempt was used in the released MATLAB data. Exported attempts include the cluster result and angular statistics. Earlier or incomplete attempts are explicitly marked **not exported / reference only**. Historical centerline annotations are separate JSON files.

Only data, documentation, original images, and a static annotation viewer are supplied. The interactive measurement program and Python environment are not included.
