# GRASP dataset inventories and marker gaps

The accompanying CSV inventories describe the recordings in the [Zenodo dataset](https://doi.org/10.5281/zenodo.24498489).

Join the four inventory CSVs on `trial`. Each of the three trial inventories contains one row per trial. The marker-gap table contains one row per uninterrupted gap in a labeled marker trajectory. All file paths are relative to the common extraction directory. SHA-256 digests refer to the exact bytes of individual CSV files.

| Shared column | Definition |
| --- | --- |
| `grasp_number`, `grasp` | One-based grasp number (1–33) and name used in the numbered folder. |
| `hand`, `participant` | Measured hand (`L` or `R`) and participant ID (`S01` or `S02`). |
| `repetition`, `trial` | Repetition 1–10 **within participant, grasp and hand**, and the full trial ID. The ID suffix ranges from 1 to 20 across participants. |

## Raw file pairs — `TRIAL_PAIRS.csv`

| Column(s) | Definition |
| --- | --- |
| `manus_file`, `motive_file`, `manus_sha256`, `motive_sha256` | Paths and SHA-256 digests for the paired raw CSVs. |
| `manus_rows`, `motive_rows` | Recorded data-row counts, excluding headers. |
| `manus_first_frame`, `manus_last_frame`, `motive_first_frame`, `motive_last_frame` | First and last frame indices, inclusive, on each modality's own zero-based clock. |
| `manus_first_s`, `manus_last_s`, `motive_first_s`, `motive_last_s` | First and last elapsed sample times in **seconds**. The raw MANUS export expresses elapsed time in milliseconds. |
| `motive_take_header_rows`, `motive_export_header_rows` | Frame counts declared in the Motive header fields “Total Frames in Take” and “Total Exported Frames,” respectively. |
| `manus_last_minus_motive_last_ms` | MANUS last elapsed sample time minus Motive last elapsed sample time, in milliseconds. |
| `unmatched_motive_rows_at_native_2_to_1_index` | Number of Motive rows whose zero-based index divided by two and rounded down would fall beyond the last MANUS row. |
| `motive_frames_with_any_labeled_marker_gap` | Number of distinct optical frames missing at least one labeled marker position. Each frame counts once. |
| `motive_labeled_marker_xyz_missing` | Number of missing labeled-marker XYZ triplets, counted once per marker per frame. |
| `motive_labeled_markers_absent_whole_trial`, `motive_labeled_markers_absent_whole_trial_count` | Marker names and their count when the labeled XYZ observations are missing throughout the trial. |
| `manus_entire_trial_zero_angles` | Glove joint-angle channels whose reported values are zero in every frame. This field and the marker-name list above use a vertical bar to separate names. An empty cell means none. |
| `motive_bone_10plus_identical_xyz_runs` | Number of maximal runs of at least ten consecutive frames with exactly the same XYZ position for a given Motive bone, summed over bones. |

Pair the files by trial ID and use their relative frame indices for registration. The Motive header fields `Take Name` and `Capture Start Time` contain the placeholder `NOT_SYNCHRONIZED`, padded to the original field length or truncated to `NOT_SYNCHRONIZ` in the `Take Name` of `Power_Disk_L_11`.

## Labeled optical marker gaps — `MOTIVE_MARKER_GAPS.csv`

| Column(s) | Definition |
| --- | --- |
| `bone_marker`, `coverage` | Motive marker label and gap location within the trial (`leading`, `interior`, `trailing` or `whole_trial`). |
| `first_frame`, `last_frame`, `frames` | Inclusive zero-based optical frame indices and gap length in frames (`last_frame − first_frame + 1`). |
| `first_time_s`, `last_time_s` | Original elapsed times of the first and last affected optical samples, in seconds at 200 Hz. |
| `csv_line_start`, `csv_line_end` | Inclusive **one-based line numbers** in the raw Motive CSV. Eight header lines precede the data, so frame 0 is on line 9. |

The table contains 5,445 gaps across 589 trials. Gaps for different markers can overlap. In `Lateral_Tripod_L_17`, all 50 designated marker labels lack XYZ observations for all 1,464 frames (0.000–7.315 s). The export contains skeletal pose estimates and 98 unlabeled tracks. For 49 of the 50 expected marker locations, an unlabeled point was within 10 mm of the position estimated from other trials in at least half the frames. The identities of these points remain unverified.

## Registered kinematics — `REGISTERED_TRIALS.csv`

| Column(s) | Definition |
| --- | --- |
| `registered_file`, `registered_sha256` | Path and digest of the registered CSV. |
| `motive_rows`, `manus_rows`, `registered_rows`, `registered_columns` | Source data-row counts, registered data-row count, and number of registered columns including frame and time. |
| `first_s`, `last_s` | Elapsed seconds of the first and last registered sample on the optical clock. |
| `raw_pair_hash_verified` | Whether both input digests matched the raw-pair inventory during the original registration audit. |
| `reproduction_exceeding_cells`, `reproduction_status` | Number of numeric cells outside the original audit's absolute tolerances and trial result. `REPRODUCED` means zero such cells. Frame and time used zero tolerance, positions 5 × 10⁻¹⁰ mm, and signed quaternion components 5 × 10⁻¹³. |
| `frame_max_abs`, `time_max_abs` | Largest absolute differences between reconstructed and archived registered values in frame index and elapsed seconds. |
| `motive_pos_max_abs`, `manus_pos_max_abs` | Largest absolute difference in an individual position component, in mm, for the optical and glove columns respectively. |
| `motive_rot_max_abs`, `manus_rot_max_abs` | Largest absolute difference in an individual signed quaternion component for each modality (dimensionless). |
| `wrist_anchor_mm` | Largest distance between the registered glove root and the optical wrist position in the trial. |
| `local_xyz_residual_mm` | Largest Euclidean distance between a registered node transformed back into the glove-local frame and its corresponding raw MANUS position. |
| `link_length_residual_mm`, `tip_pair_residual_mm` | Largest absolute change from raw glove geometry in any of the 24 hand-link lengths or ten fingertip-pair distances, respectively. |
| `held_local_residual_mm` | Largest Euclidean displacement of any glove node between the even and odd optical frames that share a glove sample, after inverse wrist and mounting transforms. All five geometry residuals are in mm. |
| `motive_frames_with_any_labeled_marker_gap_in_raw` | Number of optical frames with any missing labeled-marker position in the source trial. |

## Filtered kinematics — `FILTERED_TRIALS.csv`

| Column(s) | Definition |
| --- | --- |
| `registered_file`, `registered_sha256`, `registered_rows` | Source registered CSV path, digest and data-row count. |
| `filtered_file`, `filtered_sha256`, `filtered_rows` | Filtered motion CSV path, digest and data-row count. |
| `rowmap_file`, `rowmap_sha256` | Path and digest of the filtered file's source-row map. |
| `first_source_row0`, `last_source_row0` | First and last retained zero-based data-row indices in the registered file, inclusive. |
| `first_source_time_s`, `last_source_time_s` | Elapsed seconds of those rows on the original registered clock. |
| `leading_trim_rows`, `interior_removed_rows`, `trailing_trim_rows` | Counts of registered rows removed before the first retained row, between the first and last retained rows, and after the last retained row. |
