# Loaded-state continuum-arm dataset — base-frame coordinates and tip directions

22 reviewed configurations, prepared 2026-10-04. No annotation software is included.

## Use

```matlab
data = selected_loaded_state_data_base();
P = data(1).points_3d;       % 11 x 3 backbone points, mm
D = data(1).tipDirection;    % 1 x 3 unit vector, proximal to distal
original_id = data(1).source_index;
```

- `selected_loaded_state_data_base.m`: standalone MATLAB data, including backbone coordinates, tip directions and external-force data.
- `preview_3d.html`: interactive offline 3D preview. Open in a browser; no server or installation is needed.
- `base_coordinates_and_annotations.json`: base-frame measurements, trial results, clustering/statistics, original group mapping and per-group camera-frame origins.
- `measurement_details/`: the exact raw stereo images, original backbone annotations, tip-click records in Camera 1, numerical camera parameters and index mapping.
- `METHOD_AND_LIMITATIONS.md`: measurement method, coordinate convention and limitations.
- `SHA256SUMS.txt`: checksums for every delivered file except this checksum file itself.

The exported array has indices 1–22. Original group numbers are retained in `source_index`: 1, 3–13, 15–24. Original groups 2, 14, 25–28 are excluded. Group 5 uses five trials; all other groups use six. Do not interpret export indices as original group IDs.

All released 3D positions are in the defined base frame, in **millimeters**. Forces are in **newtons**, and directions are unit vectors. Detailed original annotation files are explicitly kept in Camera 1 / image pixels for traceability. Keep the extracted directory structure intact.
