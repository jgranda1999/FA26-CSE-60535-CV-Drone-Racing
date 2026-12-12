# Monocular Gate Perception with Course Memory for Autonomous Drone Racing

**CSE 60535 Graduate Computer Vision, Fall 2026: Semester Project**
Author(s): Jonathan Granda Acaro
Platform: AI Grand Prix virtual qualifier simulator (spec VADR-TS-003, issue 00.03)

---

# Semester Project, Part 1 (Conceptual Design)

## 1. Problem

The goal is to fly a simulated quadrotor through a course of about 20 race gates autonomously, using only a forward-facing camera (640×360, ~30 Hz) and an IMU. The simulator provides no GPS or position data, so on every frame the vision system must answer two questions: *where is the next gate relative to the drone*, and *where does the course go after it*? Gate appearance changes quickly with distance and approach angle, and the next gate is often out of view. Logged crashes happen while turning toward a gate not yet visible.

## 2. Proposed solution

The design is inspired by the competition's recommended pipeline (perception → state estimation → control). Instead of full visual SLAM, it combines live gate perception with a *course memory* recalled from past flights.

```mermaid
flowchart TD
    CAM["Camera + IMU"] --> DET["Gate + raceline detector<br/>HSV + shape filter"]
    CAM --> CNN["Learned corner CNN"]
    DET --> POSE["Gate pose<br/>PnP on inner corners"]
    CNN --> POSE
    RUNS["150 prior runs<br/>training split only"] --> MEM["Course memory<br/>embeddings + labels"]
    MEM --> REC["Recall<br/>nearest-neighbor match"]
    POSE --> EKF["State filter<br/>vision + IMU + recall"]
    REC --> EKF
    EKF --> CTRL["Velocity controller"]

    classDef live fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef memory fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    class DET,POSE,CNN,EKF live
    class RUNS,MEM,REC memory
```



*Teal: core perception (classical + learned corners). Purple: course memory (research component; deferred past Part 4).*

- **Detection.** Gates are saturated orange-red squares in a mostly gray scene, and the racing line is a bright cyan ribbon. Color thresholding followed by a shape check (four corners, known proportions) finds candidate gates. The raceline gives a look-ahead direction.
- **Learned corners.** A corner-predicting CNN refines the four inner-gate corners inside the classical detector's crop and is compared against the hand-crafted corners (required for Part 4, not a stretch goal).
- **Pose.** The gate's size is known, so its four inner corners are enough to recover its position and orientation relative to the camera (PnP).
- **Course memory.** The course is identical on every flight. Past frames are stored as image embeddings, linked to what came next (active gate, where the next gate appeared). During flight, the current frame is matched to its most similar stored frames, giving a guess of where the next gate is even when it is not visible. The memory recalls *place*, not *action*.
- **State estimation and control.** A Kalman filter fuses detection, IMU and recall. A simple controller then steers toward the estimated gate. Live closed-loop flight is a Part 5 ambition.



## 3. Research component

The research question is whether fusing live perception (a hand-crafted detector) with recalled course knowledge (data-driven retrieval) localizes the next gate better than either source alone. Detection is precise when a gate is visible but useless when it is off-screen; recall works regardless of visibility but is only as good as its match to past flights. Each source reports an uncertainty (detection quality for detection, match distance for recall) that the filter uses to weight it. Ablations will compare detection only, recall only, and the fused system on:

- gate-localization error against annotated corners,
- re-acquisition error: where recall predicted an off-screen gate versus where it is detected on reappearing,
- closed-loop gates passed.



## 4. Invariances

The detector should tolerate changes in gate distance, viewing angle, drone roll, motion blur, lighting, background clutter, gates cut off at the image edge, and JPEG artifacts. With several gates visible at once, it must pick the *next* one. Recall must tolerate small viewpoint differences between flights while still telling similar-looking course sections apart. Neither should ignore hue, the strongest cue available.

## 5. Data

**Primary dataset: 150 logged Training-mode runs** from the simulator, each with camera frames, IMU samples, race status (active gate, gate-pass times) and timestamps.

- **Labels.** Gate corners will be hand-annotated on keyframes and propagated by the detector. Gate-pass events label the memory for free.
- **Splits.** Runs are split whole, about 105 / 22 / 23 for training, validation and test, because neighboring frames are nearly identical. The memory is built only from training runs, and test runs stay untouched until the final evaluation.
- **Coverage.** The best run reached gate 2 of about 20, so the memory will initially cover only the start of the course. Elsewhere the system falls back to detection alone.

**External datasets.**

- **UZH FPV Drone Racing Dataset** ([fpv.ifi.uzh.ch](https://fpv.ifi.uzh.ch/)): real aggressive flights with camera, IMU and ground truth, for testing the state filter under realistic noise.
- **DroNet** ([rpg.ifi.uzh.ch/dronet.html](https://rpg.ifi.uzh.ch/dronet.html)): learned steering from car and bicycle footage, related work on image-to-action learning, which this design avoids.



## 6. Relevant course material


| Course topic                                                   | Use in project                                           |
| -------------------------------------------------------------- | -------------------------------------------------------- |
| Color representation, segmentation (Part II, Practicum 1)      | Gate and raceline detector                               |
| Edge detection, morphology (Part II)                           | Contour cleanup                                          |
| Features, k-NN classification (Part III, Practicum 2)          | Recall by nearest-neighbor matching                      |
| CNN features, foundation models (Part III, Practicums 3 and 5) | Frame embeddings for course memory; learned corner CNN (Part 4) |
| Pinhole model, projective geometry (Part IV, Practicum 6)      | PnP, homographies, camera tilt                           |
| Kalman filtering (Part IV)                                     | Fusing vision, IMU and recall                            |


---



## 7. Plan by project milestone


| Milestone                  | Deliverable                                                                                                     |
| -------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Part 2: Data               | Fix logger (frame loss, IMU rate, log all message types); curate 150 runs; run-level splits; corner annotations |
| Part 3: First solution     | Classical detector + PnP evaluated offline on validation runs                                                   |
| Part 4: Final solution     | Classical + learned corner CNN, metrics on known/validation data, Adam-runnable offline demo                    |
| Part 5: Final evaluation   | Same solution on unknown/sequestered data; live sim demo ambition; memory/EKF as follow-ons                     |


---



## Appendix A: First capture analysis (`run_20260731_004531`)



### A.1 Contents


| File              | Rows   | Fields                                                                                                           |
| ----------------- | ------ | ---------------------------------------------------------------------------------------------------------------- |
| `frames/*.jpg`    | 916    | 640×360 JPEG, ~68 KB median; filename = `frame_id_simtimens`                                                     |
| `frames.csv`      | 916    | `frame_id, sim_time_ns, rx_wall, file, gate_index`                                                               |
| `imu.csv`         | 16,101 | `xacc..zgyro, time_usec, time, rx_wall`                                                                          |
| `race_status.csv` | 614    | `sim_boot_time_ms, race_start_boot_time_ms, race_finish_time_ns, active_gate_index, last_gate_race_time` (~4 Hz) |




### A.2 What the run contains

This Training-mode capture contains **four attempts**, each about 10.5 s long. The simulator restarted after each crash. In every attempt the drone passed gate 0 at 3.20–3.32 s race time. It then lost control while turning toward gate 1, which was not yet in view, and crashed. The camera stream stopped about 45 s in, during attempt 4.

![Attempt 1](figures/attempt1_contact_sheet.jpg)

### A.3 Findings

1. **No pose or attitude ground truth.** The log contains no attitude, position or gate-pose messages. It is still unclear whether Training mode blocks them or the logger never subscribed to them. The next capture will log every received message type to settle this.
2. **About 30% of camera frames are lost, evenly within every attempt.** The simulator produces frames at a 32 ms period (~31 Hz). Only 916 of 1,360 frame IDs arrived, and gaps reach 13 frames (~0.4 s). The losses are spread through each attempt rather than clustered at restarts, so they point to the logger, most likely UDP chunk loss during frame reassembly. Planned fix: a dedicated receive thread and a larger socket buffer.
3. **New IMU data arrives at only ~36 Hz.** Only 1,800 of 16,101 rows contain a new sample; the rest repeat stale ones. After the camera stopped, the logger wrote about 100 s of a single frozen sample. Rows will be de-duplicated on `time_usec`, and a higher rate will be requested with `SET_MESSAGE_INTERVAL`.
4. **The three streams use different clocks.**
  - Frame `sim_time_ns` is monotonic across restarts.
  - IMU `time_usec` and race-status boot time reset on every restart, which is expected.
  - Only `rx_wall` (receive time on the logging PC) is shared by all streams.
   Synchronization will use per-attempt offsets estimated against `rx_wall`.
5. **Suspicious gravity vector at rest.** Before takeoff, the accelerometer reads (−3.00, 0.00, −9.33) m/s². The magnitude, 9.80 m/s², is correct, but the direction implies an ~18° tilt about the y-axis. Either the drone spawns tilted, or the IMU axes differ from the body frame. This must be resolved before the EKF relies on gravity.
6. **Visual appearance.** The spec diagram shows blue gates; the rendered gates are orange-red. Gate faces carry text, checker patterns, logos and a gate ID, so the outer border is not uniform, but the inner edge is clean. Inner corners are therefore the better PnP targets. Distractors include:
  - up to about 5 gates visible at once,
  - cyan floor reflections of the raceline,
  - a yellow glow beneath gates,
  - start lights near the course.

![HSV baseline](figures/hsv_baseline.jpg)

---



## Use of generative AI

I used Claude (Anthropic) as a design and analysis assistant throughout Part 1. The division of work was as follows.

**My contributions**

- **The course-memory idea.** It came from the [Monday 9/14 lecture on color imaging](https://notredame.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=e22cb1d8-c938-45e1-976c-b4c5012ff0af). There I asked Professor Czajka whether memory affects how we visually perceive an image, and I saw a possible use for that idea in the drone pipeline.
- **The data.** I collected the 150 logged Training-mode runs from the simulator.
- **External datasets.** I researched and selected UZH FPV and DroNet.
- **The core problem framing.** I identified that the vision system must follow the raceline, detect the gates, and connect both to the system that flies the drone.
- **Review.** I reviewed and edited all AI-generated text and analysis, and I made the final decisions on the architecture, research question and datasets.

**How AI and its tools were used**

- **Data analysis.** Claude ran Python scripts (pandas, OpenCV) in a sandboxed environment on my first logged run. It measured frame rate and frame loss, found duplicated IMU samples and mismatched clocks across data streams, and flagged an unexpected gravity reading at rest. It also produced the contact-sheet and HSV-threshold figures in Appendix A.
- **Spec review.** It checked the simulator specification against the camera parameters and found that the stated 90° vertical field of view is actually the horizontal one.
- **Architecture refinement.** It helped me turn my ideas into a coherent high-level architecture. It suggested replacing full SLAM with a lighter design and having the memory recall *place* rather than *action*. The learned corner CNN was later promoted from stretch to a required Part 4 deliverable. It also drew the architecture diagram.
- **Research question comparison.** It compared my memory-based research question with a more standard classical-vs-CNN detector comparison, which helped me see that my idea was more original and better matched the failures in my data. It also suggested two improvements: uncertainty weighting for recall, and a measurable re-acquisition metric.



# Semester project (Part 2): Data acquisition and preparation

# Part 2: Data Acquisition and Preparation

> **Status.** All 150 simulator runs have been collected. Only one, `run_20260731_004531`, has been analyzed so far (Appendix A). Every figure below comes from that run, the simulator spec or the UZH FPV website. Dataset-wide statistics have not been computed yet; P2.5 lists the steps that will produce them.

## P2.1 Sources

**Primary: AI Grand Prix simulator logs (collected by the author).**

- 150 Training-mode runs from the AI Grand Prix virtual qualifier simulator (spec VADR-TS-003, issue 00.03).
- Recorded with our own logger, which captures the MAVLink telemetry and the UDP camera stream.
- Each run contains `frames/*.jpg`, `frames.csv`, `imu.csv` and `race_status.csv` (Appendix A.1).
- Not public.

**Secondary: UZH FPV Drone Racing Dataset.**

- Link: [https://fpv.ifi.uzh.ch/](https://fpv.ifi.uzh.ch/)
- Paper: J. Delmerico, T. Cieslewski, H. Rebecq, M. Faessler, D. Scaramuzza, "Are We Ready for Autonomous Drone Racing? The UZH-FPV Drone Racing Dataset," *ICRA 2019*.
- License: CC BY-NC-SA 3.0.
- Use: tuning and testing the state filter (EKF) on real IMU noise with ground truth.

**Not used as data: DroNet** (Loquercio et al., *IEEE RA-L* 2018). It is related work only (Part 1, §5); its car and bicycle datasets contain no race gates.

## P2.2 Current state of the data

**Known from the analyzed run** (Appendix A):

- The run contains four attempts. Each passed gate 0, then crashed while turning toward gate 1.
- 916 of 1,360 camera frame IDs were received, so about 33% of frames were lost in the logger.
- New IMU samples arrive at about 36 Hz. Most logged rows repeat stale samples.
- The streams use different clocks. Only `rx_wall` is shared by all of them.
- No pose, attitude or gate-position ground truth was logged.
- The accelerometer at rest implies an ~18° tilt.
- The camera stream stopped during attempt 4, while the IMU and race status kept logging.

**Believed about the other 149 runs** (to be verified):

- Same file format and the same logger defects.
- Some runs reached gates 2–3; none reached further.
- The runs were flown with **different controller and CV pipeline versions**, because both were being iterated during collection. The runs are therefore not independent flights of one fixed system.

**Unknown until profiled:**

- Total attempts and frames.
- How many runs or attempts are unusable.
- Frames per gate.
- The date range and number of distinct pipeline versions.
- Whether logger defects vary across versions.
- Whether Training mode publishes pose or attitude messages at all.



## P2.3 How the data will be used


| Component (Part 1 architecture)        | Data used                                                                           | Split role                                                   |
| -------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| HSV + shape gate detector              | Frames with annotated inner-gate corners                                            | Tune on train, evaluate on validation                        |
| PnP gate pose                          | Annotated inner corners + known gate size, as pose pseudo-ground truth              | Evaluate on validation                                       |
| Course memory                          | Train-run frames → embeddings, labeled from `race_status` (active gate, pass times) | Memory built from train only; queried with validation frames |
| Recall uncertainty                     | Match distances from validation queries against the train memory                    | Calibrate on validation                                      |
| EKF                                    | Sim IMU + detections + recall; UZH FPV IMU + ground truth for noise parameters      | UZH split in P2.4                                            |
| Ablations (detection / recall / fused) | Offline replay of logged runs                                                       | Development on validation; final on test                     |
| Closed-loop gates passed               | **New flights** with the Part 4 system                                              | Not from these logs (they reflect old controllers)           |




## P2.4 Split plan

The split has not been run yet.

- **Unit: whole runs.** Individual frames or attempts are never split, because neighboring frames are nearly identical.
- **Target: 90 / 30 / 30 runs (60 / 20 / 20).** This revises Part 1's 105 / 22 / 23 so that validation and test hold enough of the rare runs that reached gates 2–3.
- **Stratified by pipeline era × deepest gate reached,** so every split contains every era and every depth.
- **Frozen test set.** The split comes from a seeded script. Test run IDs are recorded with checksums and stay untouched until Part 5.

**Expected differences between splits that matter here:**

- **Same course, different flights.** Every split flies the identical course, which course memory depends on. The splits differ in trajectories, controller versions and crash points, not in the scene.
- **Recall on unseen flights.** Validation flights are unseen and flown differently, so they test whether recall matches *place* rather than replaying a stored trajectory. Because memory labels describe place, not action, they do not depend on which controller flew.
- **Depth.** Frames near gates 2–3 are rare, so stratification is what allows recall and re-acquisition to be evaluated beyond gate 1.
- **Logger defects.** Frame loss and IMU staleness come from the logger, not the scene. The profiler will check that they are balanced across splits.

**UZH FPV split.** All sequences are forward-facing with public ground truth; figures are from the dataset page.


| Split        | Sequences              | Duration (s)           | v_max (m/s)         | Rationale                       |
| ------------ | ---------------------- | ---------------------- | ------------------- | ------------------------------- |
| Tune (train) | Indoor fwd 3, 5, 9, 10 | 54.6, 50.0, 34.0, 33.4 | 9.5, 4.9, 11.4, 9.5 | Moderate speed                  |
| Validation   | Indoor fwd 6, 7        | 32.9, 73.2             | 12.5, 12.8          | Faster, same environment        |
| Test         | Outdoor fwd 1, 3, 5    | 49.6, 92.8, 22.2       | 8.6, 14.0, 20.7     | New environment, highest speeds |




## P2.5 Steps to make the data usable

1. **Inventory.** Check that every run folder has all four files, that the CSVs parse and that the JPEGs decode. List broken runs.
2. **Batch profiler →** `runs_manifest.csv`**.** Generalize the Appendix A analysis to all runs. For each attempt (segmented at sim resets), record:
  - frame count and frame loss;
  - the rate of new IMU samples;
  - the deepest gate reached and the race time at the gate-0 pass;
  - the gravity vector at rest;
  - whether the camera stream stopped early.
3. **Era and session tagging.**
  - Take each run's start time from `rx_wall`, cross-checked against the folder-name timestamp (local time, UTC+1).
  - **Era:** the last git commit touching controller or CV code before the run started, using author dates. Eras are approximate because some runs used uncommitted changes.
  - **Session:** a group of consecutive runs with no gap longer than about 30 minutes.
  - Spot-check a few runs by hand.
4. **Exclusion rules.** Set thresholds after looking at the profiler distributions, but before splitting and before any model results. Examples: minimum frames per attempt, maximum frame loss, camera stopped early. Report how many runs and attempts are removed.
5. **Cleaning.**
  - De-duplicate IMU rows on `time_usec`.
  - Assign an attempt ID to every row.
  - Estimate per-attempt clock offsets against `rx_wall`.
  - Store cleaned data in a standard per-attempt format that the replay harness loads.
6. **Split.** Run the seeded, stratified split, write the split files and freeze the test set.
7. **Labels.**
  - **Course memory (automatic):** active gate, gate-pass times and time-to-next-pass for each frame, from `race_status`.
  - **Visibility (semi-automatic):** full, partial or no gate. Pre-filled by the HSV detector, then corrected by hand.
  - **Corners (manual):** inner-gate corners on keyframes. Validation comes first, then a small training subset for tuning the detector. The first frame after each gate reappears is also labeled, for the re-acquisition metric. Test runs are annotated only before Part 5.
  - **Pose pseudo-ground truth:** PnP on the annotated corners, using the known gate size.
8. **Logger audit capture.** Record one new run that logs every MAVLink message type. This settles whether pose or attitude is available in Training mode. If it is, record a small supplementary set with real ground truth to check the PnP pseudo-ground truth against.
9. **Resolve the gravity tilt.** Determine whether the drone spawns tilted or the IMU axes differ from the body frame, before the EKF uses gravity.
10. **UZH FPV preparation.** Download the text-format (ZIP) sequences listed in P2.4 and their calibration files. Load the IMU and ground truth into the same format the EKF test harness uses.



## P2.6 Composition (to be reported)

The objects are the **race gates**. The course has about 20 gates; the logs are expected to contain only gates 0–3. Frames with no gate visible, from turns and crashes, are kept as negatives. After steps 2–7, the report will give:

- runs, attempts and frames after exclusion, overall and per split;
- for each gate: attempts reaching it, frames as the active gate, frames visible (full or partial) and annotated keyframes;
- the number of frames with no gate visible;
- the number of eras and sessions, and runs per era.

In the analyzed run, gate 0 was the active gate in all four attempts and gate 1 became active after each gate-0 pass. Gate 1 was never passed.

## P2.7 Sample properties

**Simulator logs** (measured on the analyzed run unless marked "spec"):


| Property     | Value                                                                                                                         |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| Camera       | Single forward-facing RGB, 640×360 JPEG (~68 KB median)                                                                       |
| Intrinsics   | fx = fy = 320 px; HFoV 90°, VFoV ≈ 58.7°. The spec's stated 90° VFoV is actually the horizontal FoV.                          |
| Frame rate   | ~31 Hz produced (32 ms period); ~33% lost by the logger                                                                       |
| IMU          | 3-axis accelerometer and gyroscope, ~36 Hz new samples; `time_usec` resets every attempt                                      |
| Race status  | ~4 Hz: active gate, race start, last gate-pass time                                                                           |
| Ground truth | None logged                                                                                                                   |
| Scene        | Rendered indoor hangar: dark background, lit ceiling grid, pillars; synthetic lighting                                        |
| Gates        | Orange-red square frames with printed text, logos and gate ID; clean inner edge                                               |
| Distractors  | Up to ~5 gates visible at once, cyan raceline and its floor reflections, yellow glow beneath gates, start lights, red signage |


**UZH FPV** (from the dataset page):

- Real quadrotor flights by an expert pilot, indoors (hangar) and outdoors, with natural lighting.
- Sensors: mDAVIS (frames, events, IMU) and Snapdragon Flight (camera, IMU).
- Ground truth: Leica total station.
- Calibration: Kalibr camera intrinsics and camera–IMU extrinsics.



## P2.8 Risks and open questions

- **No pose ground truth.** If Training mode exposes no pose, evaluation relies on corner annotations and PnP pseudo-ground truth. Pose error is then measured against an estimate, not the true pose.
- **Approximate eras.** Uncommitted changes blur version boundaries. Stratification by session limits the damage.
- **Shallow coverage.** Memory and evaluation cover only the first few of about 20 gates. Deeper course sections fall back to detection only.
- **Logger defects.** If frame loss or IMU staleness differ by era, they confound comparisons across eras. The profiler checks this.
- **Annotation effort.** Corner labeling is the largest manual cost. It is limited to keyframes and prioritized for validation.
- **Sim-to-real gap.** UZH FPV tests the EKF on real IMU noise, but its camera, scene and dynamics differ from the simulator's.



## P2.9 Use of generative AI (Part 2)

Claude (Anthropic) analyzed the example run (Appendix A) and helped draft this plan. It suggested era and session tagging, depth-stratified splits and the preparation steps. I made the decisions on splits, exclusion rules and annotation. No statistics for the full dataset have been computed yet.


---



# Semester project (Part 3): First solution

# Part 3: First Solution — Classical Gate Detector + PnP Pose

> **Status.** This part implements the classical *live perception* half of the Part 1 architecture: the color-and-shape gate detector, a raceline look-ahead cue, and PnP gate pose. This is the Part 3 milestone from the plan in §7, "classical detector + PnP evaluated offline." The learned corner CNN (now required) and course-memory / EKF work are delivered in Part 4+. All code is in [`code/`](code/) and runs on the sample run shipped in [`sample-data/`](sample-data/). Everything below was produced by running that code on `run_20260731_004531`.

## P3.1 Implemented methods *(deliverable 1)*

The pipeline is **classical and training-free**: nothing is learned, so there are no model weights. It maps directly onto the course material in §6 (color segmentation, morphology, edges/contours, projective geometry). Stages, one module each under [`code/dronevision/`](code/dronevision/):

1. **Data preprocessing — `preprocessing.py`.** Loads a logged run from a `.zip` or a folder, parses `frames.csv` and `race_status.csv`, sorts frames by `sim_time_ns`, adds a relative-time column, and joins each frame to its active-gate label. It also holds the camera model from the spec (`fx=fy=320`, `cx,cy=320,180`, no distortion) and the HSV thresholds.
2. **Color segmentation — `preprocessing.gate_color_mask`.** Converts BGR→HSV and thresholds the saturated **orange-red** gate frame. Because red straddles the hue wrap-around, two hue bands (`0–14` and `166–179`) are OR-ed. A morphological **close** seals the thin gate border where printed text, logos and the gate ID interrupt it; an **open** removes speckle (signage, start lights). A parallel `raceline_color_mask` thresholds the **cyan** ribbon.
3. **Gate detection — `detector.py`.** Runs `findContours` with `RETR_CCOMP` so each red blob is returned as an outer contour (the gate *frame*) plus its holes. For every sufficiently large frame it takes the largest hole — the enclosed **inner square** — and fits a rotated rectangle (`minAreaRect`) to get four ordered corners (TL, TR, BR, BL). Candidates are shape-filtered on aspect ratio (≤ 1.8) and rectangularity (≥ 0.60) and scored by `inner_area × rectangularity / aspect_ratio`, so the top-ranked detection is the biggest, squarest, most-rectangular gate — the pipeline's guess at the **next** gate.
4. **Raceline look-ahead — `raceline.py`.** Keeps the largest cyan component in the lower image, fits a line with `cv2.fitLine`, and returns a heading plus the signed horizontal offset of the ribbon at the image bottom (a crude steer-left/right cue for when the next gate is small or off-screen).
5. **Gate pose by PnP — `pose.py`.** The inner square is a planar object of **known metric size (1.5 m, spec §3.7)**, so four image corners are solved with `cv2.solvePnP(SOLVEPNP_IPPE_SQUARE)` against the camera intrinsics. It reports range (‖t‖), bearing, elevation, and the mean reprojection error as a self-consistency score.
6. **Visualization + runner — `visualize.py`, `run_part3.py`.** Draw overlays, build the figures below, write a per-frame `results.csv`, and print a summary.

## P3.2 Justification *(deliverable 2)*

**Why color segmentation first.** Appendix A established the single strongest fact about this scene: the gates are a saturated orange-red against an almost colorless gray hangar, and the raceline is bright cyan. Part 1 §4 lists hue as "the strongest cue available." A hue threshold is therefore the highest-signal, lowest-cost first filter — it discards almost the entire background in one pass, is invariant to the brightness changes and JPEG artifacts noted as required invariances, and needs no training data, which matters because corner annotations do not exist yet (Part 2). The two-band red threshold is forced by OpenCV's hue wrap-around; the close-then-open morphology is forced by the specific defect visible in `hsv_baseline.jpg` — printed text and checker patterns punch holes in the gate border, so without closing it the inner square is not an enclosed region.

**Why contour hierarchy and the inner square, not edges+Hough.** A gate is topologically a square annulus. `RETR_CCOMP` recovers exactly that frame/hole structure for free, so the inner boundary — which Appendix A.3 identified as the *clean* PnP target (the outer border carries logos and text) — falls out directly as a hole. The classic alternative, Canny + Hough lines, was rejected: Hough would fire on the dozens of straight lines in this scene (ceiling grid, pillars, floor markings, signage) and then require fragile line-grouping to reassemble a quadrilateral, whereas color already isolates the gate so that a contour *is* the gate. `minAreaRect` rather than a strict 4-point `approxPolyDP` is used because text and the checker pattern nibble the inner edge; the rotated rectangle still yields four well-posed corners where the polygon test would reject the frame outright, and it tolerates the drone roll and partial occlusion listed as invariances.

**Why PnP on a known square.** The one piece of hard metric knowledge available is the gate's 1.5 m inner size, and the camera is a calibrated distortion-free pinhole. Four coplanar corners of a known square are the textbook input to `IPPE_SQUARE`, which is both fast and unambiguous for planar targets. This converts a pixel detection into the metric range/bearing the downstream EKF and controller actually need, and — crucially while there is no pose ground truth — its reprojection error gives a per-frame confidence that is exactly the uncertainty signal the Part 1 fusion design calls for. The raceline cue is included because Part 1 relies on it for look-ahead when the next gate is off-screen, which Appendix A showed is precisely where every attempt crashed.

## P3.3 Results and commentary *(deliverable 3)*

All three figures below were generated by `run_part3.py` on the sample run (916 frames, four crash-and-restart attempts).

**Pipeline, stage by stage.** The panel shows one frame through all four stages: input → HSV+morphology mask (gate isolated, background gone, two neighboring gates and a speck of signage surviving) → contours (amber = gate frame, green = inner hole) → the selected gate's inner corners with its PnP range and bearing. The green quad sits cleanly on the inner edge, which is why the pose is accurate.

![Part 3 pipeline stages](figures/part3_pipeline.jpg)

**Detection gallery across the run.** Green is the selected next gate, amber any secondary gate, magenta the inner corners, cyan the raceline heading, and each tile prints the PnP range/bearing. The detector tracks gate 0 from ~10 m down to point-blank, correctly prefers the nearer gate when two are visible, and recovers corners even on the extreme close-up where the "AI-GP" sign fills the frame. The empty tiles (`gates: 0`) are the turning/crash phase after gate 0, where the next gate is off-screen — exactly the failure mode Part 1 is designed to fix with course memory, and where the raceline arrow is the only remaining cue.

![Part 3 detection gallery](figures/part3_detections.jpg)

**Quantitative sanity check without labels.** Pose ground truth was never logged (Appendix A.3), so I validate PnP against physics instead. Plotting PnP range to the selected gate against time, colored by the active gate, reveals the same repeatable structure in all four attempts: while gate 0 is active (blue) the range starts near **10 m**, holds as the drone lines up, then falls to a **closest approach of 1.5–3.0 m** right at the pass; immediately afterward gate 1 (red) is re-acquired at a **larger ~17 m** range and closes until the crash. This monotone approach-then-re-acquire pattern, repeated four times, is strong evidence the metric scale is right even without annotations.

![Part 3 PnP range vs time](figures/part3_range_vs_time.png)

**Numbers (from `results.csv`).** Over the 556 frames where gate 0 is the active target, the detector fires on **89.9%**. Median PnP **reprojection error is 0.34 px** (mean 0.77, 90th-percentile 1.16) — sub-pixel, confirming the four corners are geometrically consistent with a 1.5 m square. Detection drops to **26.9%** while gate 1 is active: that phase is dominated by the off-screen-gate crash, so the low rate is a property of the flight, not a detector failure, and it quantifies the gap the Part 1 recall component must close. Overall mean is 0.68 gates/frame (max 2). The closest approach never reaches 0 m because at point-blank the inner square overflows the frame and its hole opens to the border; that, plus edge gates, is the main residual limitation.

## P3.4 How to run it *(deliverable 2: runnable code + sample file)*

A sample run is included at [`sample-data/run_20260731_004531.zip`](sample-data/) (the Appendix A run). From the repo root:

```bash
cd code
pip install -r requirements.txt
python run_part3.py --input ../sample-data/run_20260731_004531.zip --outdir out
```

This writes `out/results.csv` and the three figures above (`fig_pipeline.jpg`, `fig_detections.jpg`, `fig_range_vs_time.png`) and prints the summary. `--save-frames` additionally dumps every annotated frame. The runner accepts either the `.zip` or an extracted run folder. Full details and a library-usage snippet are in [`code/README.md`](code/README.md).

## P3.5 Limitations and next steps

- **Point-blank and edge gates.** The inner-hole method fails when the gate overflows the frame; Part 4 implements an outer-border fallback (known 2.7 m square scaled to the 1.5 m inner target) and CNN refinement.
- **"Next gate" is a heuristic.** Selection is by size/shape, not yet reconciled with the `active_gate_index` label; Part 4 will fuse this with recall and the EKF.
- **Thresholds are hand-tuned on one run.** They must be checked across the pipeline eras once the Part 2 batch profiler runs; the thresholds are centralized in `preprocessing.py` for exactly this.
- **Pose is pseudo-ground-truth.** Validation is physics-based (P3.3) until corner annotations exist; those will give true gate-localization error.

## P3.6 Model weights

This part is entirely classical, so **no model weights are produced**. The Part 4 learned-corner CNN weights are hosted on Google Drive (not pushed to GitHub), following the [EyePreserve](https://github.com/CVRL/EyePreserve) example — see the Part 4 section for the access link.

## P3.7 Use of generative AI (Part 3)

Claude (Anthropic) helped implement and document this part. **My contributions:** I set the scope (classical detector + PnP for Part 3, memory/EKF deferred), chose the inner square as the PnP target and the hue-first strategy based on my Appendix A analysis, and decided to validate pose against the physics of the approach since no ground truth exists. **How AI was used:** it wrote the `dronevision` modules and `run_part3.py` to my design, tuned the HSV/morphology/shape thresholds against frames from the sample run, pulled the gate geometry (1.5 m) and intrinsics from the simulator spec, and generated the three figures and the metrics in P3.3. I reviewed the code and the figures and confirmed the reported numbers against `results.csv`.

---



# Semester project (Part 4): Final solution

# Part 4: Final Solution — Classical Detector + Learned Corner CNN

> **Status.** Part 4 delivers a fully-working **offline** perception stack on known/validation data: the Part 3 classical detector (with a point-blank / border outer-frame fallback), a learned corner CNN that refines the four inner corners, PnP pose for both, train/val metrics, and a zero-edit demo for Adam. Course memory, EKF fusion, and live closed-loop control are **not** required for this custom project's Part 4 (confirmed with the instructor); they are Part 5 / follow-on work. The CNN is a **required** deliverable (no longer a stretch goal).

## P4.1 Methods applied

1. **Classical HSV + shape gate detector** ([`code/dronevision/detector.py`](code/dronevision/detector.py)) — Part 3 pipeline: orange-red dual-band HSV mask, morphology, `RETR_CCOMP` contours, inner-square `minAreaRect` corners, raceline cue, PnP (`IPPE_SQUARE`).
2. **Outer-frame fallback (small improvement)** — when the inner hole is missing or the hole quad clips the image border (point-blank / edge overflow), approximate the 1.5 m inner square by scaling the 2.7 m outer red-frame quad toward its centre (`INNER_FROM_OUTER_SCALE = 1.5/2.7`).
3. **Learned corner CNN** ([`code/dronevision/corner_cnn.py`](code/dronevision/corner_cnn.py)) — tiny PyTorch regressor (4 conv blocks + FC) that predicts 8 normalized corner coordinates inside a 128×128 crop around the classical detection; mapped back to image pixels for PnP.
4. **Multi-run dataset + frozen split** — profiled the full recordings archive (**250** run folders; 231 usable after exclusion) into [`data/runs_manifest.csv`](data/runs_manifest.csv); seeded 60/20/20 split by era × depth → [`data/splits/`](data/splits/) (**138 / 47 / 46**). Test IDs stay untouched until Part 5.
5. **Pseudo-label supervision** — classical corners on **train runs** supervise the CNN; metrics are reported on **held-out val runs** (not frames from the same flight). Adam’s demo still uses the single shipped sample zip.

## P4.2 Justification

**Why keep the classical detector.** Appendix A and Part 3 established that hue is the strongest cue in this hangar scene. Color + topology remains the cheapest, training-free way to propose a gate ROI and a next-gate ranking when several gates are visible. It also supplies the only available corner targets until hand annotations exist.

**Why add a learned corner CNN.** Part 3's residual failures are geometric: point-blank overflow, border-clipped holes, and text/checker nibbling on the inner edge. A small CNN can refine corners under appearance variation (blur, JPEG, partial frames) that hard thresholds do not encode. Predicting corners inside a classical crop keeps the model tiny and keeps failure modes interpretable (no detection ⇒ no crop ⇒ no CNN call). Comparing classical vs CNN on the same frames is the graduate research challenge for this deliverable: does a learned refiner improve geometric consistency (PnP reprojection) over the hand-crafted corners?

**Why multi-run val (not one zip).** Validating only inside one flight mostly tests near-duplicate frames. Holding out **whole runs** checks that the CNN generalizes across trajectories, eras, and crash patterns — closer to what a “validation subset” means in Part 2. The shipped sample remains Adam’s zero-edit demo; multi-run numbers are the generalization evidence.

**Why pseudo-labels.** Full hand corner annotation is still outstanding. Classical corners let the pipeline run end-to-end now; scores are relative to that teacher until Part 2 annotations exist.

**Why defer memory / EKF / live control.** The syllabus Part 4 asks for a fully-working solution on **known** data with a runnable demo. Adam did not require a live race demo for this custom project. Live sim I/O and closed-loop flight are the Part 5 ambition; memory/EKF remain the research follow-ons for off-screen gates.

## P4.3 Performance on train / validation

### Multi-run (primary)

Archive: Drive recordings zip → 250 runs → 231 usable. Split seed `60535`. CNN trained on a stratified subsample of train-run pseudo-labels (**10,689** frames / **138** runs) and evaluated on held-out val-run labels (**4,700** frames / **47** runs). Metrics from [`code/scripts/eval_multi_run.py`](code/scripts/eval_multi_run.py).

| Split | Runs | Labeled frames (eval) | Classic median reproj (px) | CNN median reproj (px) | CNN vs classic median L2 (px) |
|-------|------|-----------------------|----------------------------|------------------------|-------------------------------|
| train | 138 | 10,689 | 0.31 | 0.29 | 0.94 |
| val (held-out runs) | 47 | 4,700 | 0.30 | **0.23** | 0.69 |

Val mean PnP reprojection: classical 0.38 px, CNN 0.37 px. Outer-fallback remains important in the full label export (~20% of detections).

### Single-sample demo (Adam)

On [`sample-data/run_20260731_004531.zip`](sample-data/) (also in the val split): overall detection **73.7%**; gate-0 detection **98.9%** with outer fallback (was 89.9% in Part 3). Figures below are from `run_part4.py` on that sample.

![Classical vs CNN](figures/part4_classical_vs_cnn.jpg)

![Part 4 gallery](figures/part4_gallery.jpg)

## P4.4 Commentary and ideas for improvement 

**Commentary.** On **47 held-out validation runs**, the CNN’s median PnP reprojection (**0.23 px**) is slightly better than classical (**0.30 px**), with median corner disagreement ~0.7 px. That is the right sign for a refiner: it tracks the teacher closely while improving geometric consistency a little, without collapsing when the flight / era changes. Training and validating only inside one run would have overstated generalization; the multi-run split is the meaningful Part 4 result.

The outer-frame fallback remains the clearest detection win on the demo sample (gate-0 **89.9% → 98.9%**). Off-screen gates after a pass still dominate missed detections — neither classical nor CNN invents a gate outside the image; course memory is still the right Part 5 research follow-on.

Caveat: scores use classical pseudo-labels, not hand corners. Part 5 should re-score on the frozen test split (`data/splits/test.txt`, 46 runs) and, when available, true annotations.

**Ideas for improvement.**

1. Hand-annotate validation keyframes (Part 2 plan) and retrain / score against true corners.
2. Heatmap / confidence head so the EKF can down-weight bad refinements.
3. Course-memory recall for off-screen next-gate hypotheses (Part 1 research question).
4. EKF fusion of vision + IMU once gravity-tilt is resolved.
5. Live MAVLink / UDP closed-loop demo on the simulator (**Part 5 ambition**).

**Improvement implemented prior to final testing:** the outer-frame fallback (§P4.1), which targets the Part 3 point-blank / edge-gate limitation.

## P4.5 Runnable code + sample

From the repo root:

```bash
cd code
pip install -r requirements.txt
python run_part4.py
```

No path edits required: the default `--input` is [`sample-data/run_20260731_004531.zip`](sample-data/run_20260731_004531.zip). The script writes `out/part4_results.csv`, `out/fig_classical_vs_cnn.jpg`, and `out/fig_part4_gallery.jpg`, and prints the metric summary. Add `--show` to open an OpenCV window. Full details: [`code/README.md`](code/README.md).

## P4.6 Model weights

Weights are **not** pushed to GitHub. Host them on Google Drive, grant Adam access, and keep the link here ([EyePreserve](https://github.com/CVRL/EyePreserve) pattern):

- **Corner CNN weights:** [Google Drive folder](https://drive.google.com/drive/folders/1YHtUqGxxiB3uvblG4h_oOPKKnPfqMUEw?usp=sharing) (`corner_cnn.pt`; retrained from the committed recipe in Part 5, see P5.2)
- Env override: `CORNER_CNN_DRIVE_URL=... python run_part4.py`
- If weights are absent and no URL is set, `run_part4.py` auto-trains a quick model on the sample so the demo still runs with zero edits.

## P4.7 Part 5 next steps

- Evaluate the same stack on the frozen test split in [`data/splits/test.txt`](data/splits/test.txt) (46 runs; do not train on these).
- Wire `detect_gates` / `predict_corners` / `estimate_gate_pose` to live camera + IMU streams for a real-time sim demo.
- Revisit course memory + EKF once live perception is stable.

**Recordings archive (local / Drive, not in git):** https://drive.google.com/file/d/1ss_sqojR-ypow5OLYwiiSn95LnikLdZm/view?usp=sharing

## P4.8 Use of generative AI (Part 4)

Cursor / Claude helped implement the corner CNN, training scripts, outer-frame fallback, `run_part4.py`, and this report section. **My contributions:** decided that the CNN is required, locked Part 4 to offline known-data evaluation, deferred live closed-loop to Part 5 after confirming with the instructor, chose pseudo-labels + attempt-based split, and selected the outer-frame fallback as the one small improvement. I review the metrics and figures before submission.

---

# Semester project (Part 5): Final update

# Part 5: Test on Sequestered Data + Heatmap Corner Head with Confidence

> **Status.** Every number in this section comes from the 46-run test split frozen in Part 4 (seed `60535`), plus 138 test frames whose corners I annotated by hand for this part. No test run appears in any label, training or validation file from Parts 2–4 (checked by run ID). The one improvement implemented is the confidence head proposed in P4.4 (idea 2). **The live simulator demo listed as a Part 5 ambition could not be done:** after the competition, the AI-GP organizers closed every event in the simulator (v1.0.3391), so no course can be loaded. The evaluation is therefore offline, as in Part 4.

## P5.1 Test dataset

| | Train | Val | **Test** |
|---|---|---|---|
| Runs (whole flights) | 138 | 47 | **46** |
| Camera frames | 196,863 | 57,866 | **61,498** |
| Attempts (crash → restart) | 630 | 181 | **197** |
| Flight time | 2.1 h | 0.8 h | **0.7 h** |
| Runs by recording period (Jun / early Jul / late Jul) | 45 / 26 / 67 | 15 / 9 / 23 | **15 / 10 / 21** |
| Runs by deepest gate (g0 / g1 / g2+) | 22 / 99 / 17 | 9 / 33 / 5 | **7 / 33 / 6** |
| Hand-annotated frames | none | none | **138** (118 with the next gate visible, 20 without) |

**How it differs from train/val.** The split is by whole run, so every test frame comes from a flight the method has never seen: a different trajectory, speed profile, crash and restart sequence, and camera frame-loss pattern. The three recording periods also correspond to different controller and logger versions (Part 2), and the stratified split puts each period in the test set in about the same proportion as in train. The test set also brings **a new kind of label**: 138 frames (3 random frames per run, drawn without looking at any model output) with the four inner corners of the *next* gate clicked by hand, or marked "not visible". Parts 3–4 had only classical pseudo-labels, so these are the first labels in the project that are independent of the classical detector.

**Why this is sufficient, and where it falls short.** The course, gates and lighting are identical on every flight (that is the premise of the project), so the deployment question is whether the pipeline generalizes *across flights*, not across environments. Whole-run holdout across all three recording periods tests that directly, and the hand labels make it possible to measure accuracy rather than agreement with the teacher. The limitation: the test set does not cover a new course, new lighting or real camera images, and it contains few frames beyond gate 2 because no logged run got far into the course.

## P5.2 Test metrics (same as Part 4)

Part 4 metrics, with each split sampled as 100 random detected frames per run. The first column reproduces the Part 4 validation set; see P5.4(a) for why the second column is the fair comparison.

| Metric | Val, Part 4 sample | Val, random (same protocol as test) | **Test** |
|---|---|---|---|
| Frame-level detection rate, all frames | 92.5% | 92.5% | **93.2%** |
| … gate 0 / gate 1 / gate 2+ | 98.3 / 74.6 / 90.7% | same | **98.2 / 76.2 / 90.9%** |
| Classical PnP reprojection, median / mean (px) | 0.300 / 0.38 | 0.322 / 1.27 | **0.322 / 1.87** |
| Corner CNN (Part 4) reprojection, median / mean (px) | 0.183 / 0.34 | 0.302 / 1.21 | **0.331 / 1.71** |
| Heatmap head (Part 5) reprojection, median / mean (px) | 0.242 / 0.38 | 0.343 / 1.23 | **0.353 / 1.70** |
| CNN vs classical corners, median L2 (px) | 0.48 | 0.70 | **0.68** |
| Frames with classical reprojection > 2 px | 0.0% | 4.6% | **5.6%** |

The Part 4 CNN was retrained with the committed recipe, because the original weights were never uploaded. With the same validation rows and evaluation script, classical numbers reproduce exactly (0.300 px) and the CNN lands at 0.18 px against the 0.23 px reported in Part 4. Training is unseeded, so a small difference is expected.

**Metrics against hand ground truth** (test only; the next gate is "correct" when the detected centre lies within half a gate side of the hand-labeled centre):

| Detection outcome (138 frames) | Count |
|---|---|
| Next gate visible, correct gate ranked first | 106 / 118 (**89.8%**) |
| Next gate visible, a different gate ranked first | 8 |
| Next gate visible, no detection | 4 |
| Next gate not visible, detector still reports a gate (false alarm) | **10 / 20** |

| Correct-gate frames (n = 106) | Classical | Corner CNN (P4) | Heatmap (P5) | Heatmap + gate (P5) |
|---|---|---|---|---|
| Corner error vs hand GT, median (px) | 2.45 | 2.63 | **2.34** | 2.39 |
| … mean / 90th percentile (px) | 4.12 / 7.88 | 4.31 / 8.10 | **3.83 / 7.12** | 4.06 / 7.49 |
| … inner-hole detections (n = 91), median | **2.24** | 2.48 | 2.30 | 2.30 |
| … outer-frame fallback (n = 15), median | 5.92 | 4.26 | **3.99** | 5.67 |
| PnP range error, median | **5.4%** | 6.0% | 5.9% | 6.1% |
| PnP bearing error, median | 0.11° | 0.12° | 0.13° | 0.13° |

![True corner error CDF](figures/part5_error_cdf.png)

## P5.3 The improvement: heatmap corner head with confidence

**What was built** ([`code/dronevision/corner_heatmap.py`](code/dronevision/corner_heatmap.py)). In place of the Part 4 regressor (conv → fully connected → 8 numbers), a small U-Net (1.5 M parameters) predicts one 64×64 heatmap per corner inside the same 128×128 crop. Corners are read out with a differentiable soft-argmax (DSNT), and the spread of each heatmap, σ, converted to image pixels, is the model's uncertainty. The worst corner, σ_max, is the gate-level confidence. When σ_max > τ the refinement is rejected and the classical corners are kept. Training uses exactly the Part 4 crops, augmentation and pseudo-labels, so the head is the only difference. τ = 5.83 px (95th percentile of validation σ_max) was fixed before the test split was opened.

**Did it generalize better?** Partly. Against hand ground truth, the raw heatmap head is the most accurate of the three corner estimators: mean error 3.83 vs 4.12 px classical (paired bootstrap 95% CI of the difference: −0.77 to −0.01 px; Wilcoxon p = 0.06), and a lower 90th percentile (7.1 vs 7.9 px). The Part 4 CNN is slightly *worse* than its teacher on test (+0.19 px mean, n.s.). The heatmap head's gain is concentrated where the teacher is weakest: on outer-frame fallback detections it beats classical on 13 of 15 frames (median 3.99 vs 5.92 px), and it cuts the worst border-clipped case from 53 to 32 px. Spatial heatmaps can place a corner where the image evidence is, rather than regressing toward the average quad shape, which explains why they cope better with partial and point-blank gates.

**The confidence works; the gate as designed does not.** σ_max tracks real error on unseen flights: Spearman ρ = 0.68 against hand-labeled error, and AUROC 0.76 for flagging corners more than 5 px off. On the pseudo-labeled test sample, the gate accepted 84% of normal frames but only 1.2% of the frames with reprojection above 2 px. **But rejecting a refinement means falling back to classical corners, and those are worse on exactly the hard frames:** on the 22 rejected test frames the heatmap head was better than classical 68% of the time. Gating therefore throws away most of the gain (mean 4.06 vs 3.83 px). Two lessons:
1. The confidence should weight the measurement (as in the EKF from Part 1), not drive a hard switch to a weaker estimator.
2. τ was calibrated on the Part 4 validation sample, which turned out to be filtered (P5.4a). The gate accepted 95% there but only 79–81% on unfiltered validation and test. I did not re-tune τ after seeing test results; re-calibrating it on unfiltered validation is the obvious fix.

![Confidence vs error](figures/part5_confidence.png)

## P5.4 Why performance degrades on test

**(a) The largest apparent drop is a validation artifact, not a test effect.** Part 4 reported 0.30 / 0.23 px (classical / CNN) median reprojection on validation. Comparing it with the test numbers uncovered a problem: the 4,700 validation rows in `data/labels_multi_train.csv` were a **filtered** subsample. The subsample has no border-touching detections, no detection score below 40, and no frame with reprojection above 1.67 px, while the full validation label set has 5.7% of frames above 2 px. No committed script produces this file, so the filter was applied ad hoc during Part 4. Scored with the same random protocol as test, validation and test are close: identical classical medians (0.322 px), detection rates within one point, and a 4.6% vs 5.6% tail. **The Part 4 CNN's apparent 40% advantage (0.18 vs 0.30 px) shrinks to 6% on unfiltered validation and turns into a small loss on test.** The remaining validation→test difference is a heavier tail (mean 1.27 → 1.87 px), concentrated in a few runs and in outer-fallback detections (17% of those exceed 2 px, against 3% of inner-hole detections).

**(b) Pseudo-label metrics hide a real ~2.4 px error and a 6% size bias.** Reprojection error measures only how square-like the four corners are, and "CNN vs classical" measures agreement with the teacher. Neither shows that the corners are in the right place. Against hand labels, the typical corner error is 2.4 px, about 8× the reprojection number. The main cause is systematic: `minAreaRect` returns the smallest rectangle that *encloses* the hole contour, so it always sits on or outside the true inner edge, and every bump or perspective tilt pushes it further out. Classical quads are a median **6.1% larger** than the hand-labeled square (IQR 3.3–9.3%) at every gate size, and PnP therefore places the gate **5.4% too close in 96% of frames** (about 0.6 m at the typical 11 m range). Both learned models were trained on these corners and inherit the bias (6.3% and 5.9%). A model trained only on pseudo-labels cannot remove its teacher's systematic error, so learning alone could never fix it.

![Corner size bias](figures/part5_corner_bias.jpg)

*Typical (median-error) test frames, zoomed: the classical quad (blue) sits outside the hand-labeled inner edge (white) on all sides.*

**(c) Picking the next gate fails when the next gate is not in view.** The largest error source in practice is not corner precision but the choice of gate. In 10 of the 20 annotated frames where the next gate was off-screen, the detector still reported a gate, usually a passed or distant gate found through the outer-frame fallback. It also ranked the wrong gate first in 8 of 118 frames where the next gate was visible. The detector has no notion of course order, so it ranks gates by size and squareness. This is the same failure that crashed the logged flights in Appendix A (turning toward a gate that is not yet visible), and it is what the course-memory component from Part 1 was designed to address.

![Off-screen next gate](figures/part5_offscreen.gif)

*Test run `run_20260705_003801`: after gate 0 is passed (the active gate switches to 1), the drone turns toward gate 1, which is out of view, and the detector keeps reporting other gates as "next" (blue = selected detection, gray = others, aqua = heatmap corners).*

**(d) The remaining failures are rare appearance cases** ([gallery](figures/part5_failures.jpg)):
- **Distant gates at the race start:** all 4 misses are gates only about 20 px wide in the first frames of an attempt.
- **The start gate:** a lit display inside its frame is taken for the inner square (19.6 px error).
- **Point-blank gates clipped by the image border:** the outer-fallback estimate cannot recover corners outside the image (35–53 px error).
- **Extreme roll during crashes.**

The Part 4 filter (no border-touching detections, score ≥ 40) removed most frames of this kind from validation, which is why they look like "test degradation".

![Failure gallery](figures/part5_failures.jpg)

**What I would do next.** Fit the four inner edges with sub-pixel line fitting instead of using the enclosing rectangle, and calibrate any remaining scale against hand labels from validation runs (b). Fuse the heatmap confidence as a measurement weight instead of a hard gate, with τ calibrated on unfiltered validation (P5.3). Implement the course-memory prior so the system knows which gate comes next (c).

## P5.5 Extension: course memory + EKF (the Part 1 research question)

Parts 3–5 built the live-perception half of the Part 1 architecture. P5.4(c) showed where it breaks: when the next gate is out of view, or when several gates are visible, the detector reports the wrong gate. That is the gap course memory was designed to fill, so I built and evaluated the remaining state-estimation components offline on real simulator flights.

**Data with ground truth.** 26 of the 231 usable runs (all from the June recording period) were flown on a simulator build that also logged the drone pose and the gate map (`gates.json`, one fixed 6-gate course). Within the frozen Part 4 split they are **16 train / 4 val / 5 test** flights (one val run lacks per-frame pose). For every frame, the ground truth is the next gate's horizontal bearing and range, computed from pose and gate map. It matches detected gate centres to a 0.24° median on test frames.

**Components** ([`code/dronevision/memory.py`](code/dronevision/memory.py), [`code/dronevision/gate_ekf.py`](code/dronevision/gate_ekf.py)):
- **Course memory and recall.** Each frame of the 16 training flights is stored as an ImageNet ResNet-18 global descriptor (no training on race data), labeled with where the next gate was and keyed by the active gate index, which the simulator reports live. Recall returns the median label of the 10 most similar stored frames, with an uncertainty from the neighbours' spread and similarity. It needs only the image, so it works whether or not the gate is visible.
- **EKF.** State: next-gate bearing, range and closing speed. The gyro yaw rate drives the prediction. Detections update the state only if they pass a Mahalanobis gate, so a wrong gate or a false alarm that the detector ranked first can be rejected. Recall updates every frame, and a gate pass re-initialises the state from recall.
- **Camera model for detections.** A pixel is converted to a horizontal bearing using the 20° camera tilt and the drone's roll and pitch. The three parameters were fitted on training flights and came out physically consistent (tilt 20.7°, roll/pitch gains 0.95/1.03). This halves the detection bearing error on validation (0.51° → 0.24°).

Noise parameters were grid-searched on the validation flights; the test flights were run once.

**Results on the 5 test flights** (next-gate bearing error, mean with each frame capped at 30°; 6,584 in-race frames):

| Frames | Detection only (Parts 3–5) | Recall only | EKF: vision + IMU | EKF: vision + IMU + recall |
|---|---|---|---|---|
| All in-race | 5.07° | **0.93°** | 5.83° | 1.23° |
| Next gate off-screen (n = 333) | 29.1° | **9.2°** | 29.5° | 10.4° |
| Detector's top pick is the wrong gate (n = 723) | 20.5° | **1.7°** | 17.5° | 2.8° |
| First second after a gate pass (n = 1,004) | 4.2° | **0.65°** | 5.1° | 1.05° |
| Range error, median (all) | 6.4% | 1.2% | 9.1% | **1.0%** |
| Reports a gate while the next gate is off-screen | 100% | n/a | 65% | **16%** |

**Answer to the research question.** Recalled course knowledge localises the next gate far better than live detection alone: about 5× lower error overall and 12× lower when the detector picks the wrong gate. Recall also removes most false alarms when the gate is off-screen. Validation showed the same ranking. **Fusing recall with detection did not beat recall alone on these flights.** The fused EKF stays close to recall and keeps the best range estimate, but detections add no bearing accuracy on top of recall.

**Why, and the main caveat.** All 26 ground-truth flights were flown by the same ground-truth guidance controller, so their trajectories repeat closely and the memory has almost always seen nearly the same view. This makes recall look better than it would for a pilot flying different lines, and it leaves little for detection to correct. The fusion design is meant for exactly the case these logs do not contain: a flight that departs from memory. Testing that needs new flights with a different pilot, which is the closed-loop work below. Two further limitations: the memory labels come from simulator ground truth on the training flights (Part 1 planned to derive them from later detections), and roll/pitch for the camera model come from logged attitude, which on a real drone would come from the AHRS.

## P5.6 Closed-loop flight in Gazebo (in place of the AI-GP live demo)

The AI-GP simulator no longer loads any course (all events were closed after the competition), so the live demo planned for Part 5 was rebuilt on open tools. The full pipeline now flies closed-loop, in real time, on courses it has never seen.

**Setup** ([`sim/`](sim/)):
- **Simulator.** PX4 SITL + Gazebo (gz-sim 10). Gates are AI-GP-style orange squares (2.7 m outer, 1.5 m opening). The camera matches the AI-GP spec: 640×360, 90° HFOV, 20° up-tilt, 30 Hz.
- **Same interface as AI-GP.** A bridge streams camera frames over the AI-GP UDP chunked-JPEG protocol and publishes race status (the active gate), as the AI-GP simulator did. The pilot code would therefore run unchanged on a restored AI-GP simulator. The bridge also acts as referee: a gate counts as passed when the drone crosses its plane inside the opening, and lap time is simulation time from leaving the pad.
- **Pilot** ([`sim/pilot/pilot.py`](sim/pilot/pilot.py)). Unchanged Part 3 detector → horizontal bearing/range/height through the 20° camera model → next-gate EKF (gyro prediction) → guidance → PX4 velocity setpoints. The MAVLink plumbing and guidance lessons ("do not yaw-chase the gate", slow down by distance) are adapted from the UAV-ND team autopilot ([`UAV-ND/ai-gp-autopilot`](https://github.com/UAV-ND/ai-gp-autopilot), contributors including WinstonT and myself).
- **Courses** ([`sim/gz/gen_course.py`](sim/gz/gen_course.py), [figure](figures/gz_courses.png)):
  - the 6-gate AI-GP course rebuilt from the logged gate map;
  - `course20`, a 429 m, 20-gate flowing course;
  - five **unseen** random 20-gate maps (`map_a`–`map_e`) that played no part in developing the pilot (`map_d` and `map_e` were generated after the pilot was finished);
  - `tech20`, a compact technical map: 20 gates in 70 × 82 m, 9 turns of 60–93°, and S-curves.

**Pilots compared** (same guidance; they differ only in how the next gate is estimated):
- **perfect perception**: ground-truth gate position, the upper bound.
- **detection only**: the Part 3–5 pipeline as is (top-ranked detection).
- **vision**: map-agnostic, no memory. Detection + EKF plus three rules that need no map:
  - **nearest-gate association**: the next gate is the nearest one in roughly the right direction, so a much farther gate is the one behind it;
  - **look-ahead**: the next gate is often seen off to the side while approaching the current one, so its course-relative direction is remembered;
  - **search** when nothing has been seen yet.
- **vision + course memory**: the P5.5 fused design. Recall from 4 ground-truth laps of that course is stored course-relative (bearing + gyro heading), so it recalls *place*, not *nose direction*.

**Results** (final code, every run listed; lap time in simulation seconds; detection-only and perfect perception flown once per course):

| Course | Perfect perception | Detection only | Vision, no memory | Vision + course memory |
|---|---|---|---|---|
| course20 (429 m, 7 m/s) | 20/20, 69.3 s | crash after 7 | **3 of 3 clean**, 73.5 / 73.2 / 73.4 s | — |
| map_a, unseen (451 m, 7 m/s) | 20/20, 72.4 s | crash after 2 | **3 of 3 clean**, 77.0 / 77.9 / 77.9 s | — |
| map_b, unseen (430 m, 7 m/s) | 20/20, 67.8 s | crash after 1 | **3 of 3 clean**, 72.3 / 72.0 / 72.1 s | — |
| map_c, unseen (429 m, 7 m/s) | 20/20, 67.0 s | crash after 0 | **3 of 3 clean**, 70.9 / 71.1 / 71.1 s | — |
| map_d, unseen (447 m, 7 m/s) | 20/20, 72.2 s | — | **20/20, 75.7 s** | — |
| map_e, unseen (432 m, 7 m/s) | 20/20, 70.4 s | — | **20/20, 74.0 s** | — |
| tech20, compact (236 m, 5 m/s) | 20/20, 61.3 s | crash after 1 | crash after 2 | **4 of 4 clean**, 63.3 / 63.2 s batch, 63.3 / 63.1 s live demos (flown just before the final range fix) |

![Trajectories](figures/gz_trajectories.png)

![tech20 S-curves, vision + course memory](figures/gz_tech20_scurves.gif)

*tech20 S-curves (gates 11–17) flown by the vision + memory pilot in a live demo. Blue outline = the gate the estimator accepted, gray = other gates, green cross = the pilot's 3-D next-gate estimate. The full lap is in [`figures/gz_tech20_fused_lap.mp4`](figures/gz_tech20_fused_lap.mp4).*

**What this shows.**
1. **The perception pipeline generalizes across maps.** On every flowing course, including five random maps it never saw, the map-agnostic vision pilot completed all 20 gates in **every one of its 14 runs**, within 3.5–5.5 s of perfect perception and with lap times repeatable to under 1 s across runs on the same map. The same detector without the EKF and association rules (detection only) crashes within the first few gates everywhere, usually by chasing a farther gate after a turn.
2. **Course memory is what solves ambiguous courses, which answers the Part 1 research question in closed loop.** On tech20, gates further down the course are visible from almost everywhere, while the real next gate is often 75–95° off to the side. Without course knowledge the vision pilot cannot tell which visible gate is next and fails at the first hairpin. With recall from 4 laps it completed 4 of 4 laps. Offline (P5.5), fusion could not beat recall because the logged flights repeated each other. Here, every closed-loop flight departs from memory, and the fusion design is what makes recall usable: detections correct recall when the drone is off the memorised line, and recall resolves which gate is next.

**Speed (6-gate AI-GP course).** With perfect perception the guidance flies clean laps up to 13 m/s (15.7 s). This needed velocity-vector steering, so sideways momentum does not slide the drone into the frame. The vision + memory pilot is clean up to **9 m/s (19.95 s, against 19.37 s for perfect perception)** and fails at 10–11 m/s on the steep climb.

Three fixes were needed to reach 9 m/s:
- **course-relative recall**, because at speed the nose lags the direction of travel;
- **asynchronous CPU recall**, because GPU recall stalled for up to 1 s when sharing the GPU with Gazebo's renderer under WSL;
- **memory laps flown at race speed**.

**Lessons and limitations.**
- The failures were all about *which gate* and *when*, not corner accuracy: off-screen next gates, a farther gate seen through the current one, recall from a different line, and a far gate's height used as a prior. Each was fixed with a general rule, not per-map tuning.
- tech20 is flown at 5 m/s. Above that, even perfect perception can enter a gate at an angle after a hairpin. Aiming along the gate's PnP normal (`--align`) was tried and made things worse, probably because of IPPE's normal-flip ambiguity at mid range. A racing-line planner that uses gate orientation is the natural next step.
- Simplifications: Gazebo's appearance is far simpler than AI-GP's scanned environments; the referee supplies the active-gate index (as AI-GP did); memory labels come from simulator ground truth on recording laps; and PX4's internal velocity controller uses its own GPS-aided estimate. The pilot's perception uses only camera, gyro and attitude.
- A late bug surfaced on `map_e`: during a search after a sharp turn the range estimate drifted, so the "much farther = the gate behind" rule rejected the real gate. That rule now applies only once the range has been measured, and every vision and fused run in the table was re-flown with this final code. All 114 runs, including development and superseded runs, are in [`data/gz_results/closed_loop_runs.csv`](data/gz_results/closed_loop_runs.csv).

## P5.7 How to reproduce

The [recordings archive](https://drive.google.com/file/d/1ss_sqojR-ypow5OLYwiiSn95LnikLdZm/view?usp=sharing) goes in `data/raw/runs_150.zip`. From the repo root, after `pip install -r code/requirements.txt`:

```bash
python code/scripts/extract_split_runs.py --zip data/raw/runs_150.zip --outdir data/recordings --splits train,val,test
python code/scripts/train_corner_cnn.py --recordings data/recordings --labels data/labels_multi_train.csv --outdir code/weights --epochs 12
python code/scripts/train_corner_heatmap.py            # Part 5 head; fixes tau on val
python code/scripts/part5_detect_all.py --split val
python code/scripts/part5_detect_all.py --split test --i-understand-this-is-test
python code/scripts/eval_part5.py                      # Part 4 metrics, val (Part 4 sample) + test
python code/scripts/eval_part5.py --splits val --part4-labels NONE \
       --out data/part5_metrics_val_random.csv --summary data/part5_summary_val_random.csv
python code/scripts/eval_gt.py                         # hand-label metrics (data/part5_gt/annotations.json)
python code/scripts/part5_figures.py
# P5.5 extension (course memory + EKF, ground-truth course)
python code/scripts/memory_build_dataset.py     # per-frame GT bearing/range, candidates, gyro
python code/scripts/memory_embed.py             # ResNet-18 descriptors
python code/scripts/memory_tune.py              # EKF noise grid on val only
python code/scripts/memory_eval.py --split test # ablation (run once)
```

`code/scripts/make_annotation_set.py` rebuilds the blind annotation sample and the browser-based labeling tool.

**Closed loop (P5.6).** Requires PX4-Autopilot built for SITL (`make px4_sitl`) and Gazebo gz-sim ≥ 8; paths are set in [`sim/gz/env.sh`](sim/gz/env.sh). One simulation runs at a time.

```bash
python3 sim/gz/gen_course.py --n 20 --seed 7 --sharp-every 2 --profile technical --name tech20   # or any seed/profile
(cd sim/gz && python3 make_world.py --course tech20.json --outdir .)
# watch a lap live (Gazebo window + pilot view); modes: vision | fused | det | gt
AIGP_COURSE=map_a  ./sim/demo_live.sh vision 1 7      # unseen map, no memory
# course memory for the fused pilot: 4 ground-truth laps, then embed them
for s in 1 2 3 4; do AIGP_COURSE=tech20 ./sim/run_trial.sh gt $s data/gz_runs/tech20_gt_seed$s --save-frames --v-cruise-random --steer vector; done
AIGP_COURSE=tech20 python sim/build_gz_memory.py
AIGP_COURSE=tech20 ./sim/demo_live.sh fused 1 5
./sim/run_showcase.sh            # the P5.6 results table (background batch)
python sim/summarize_results.py  # -> data/gz_results/closed_loop_runs.csv
./sim/gz/stop_all.sh
```

## P5.8 Model weights

Not pushed to GitHub (EyePreserve pattern):
- **Corner CNN (Part 4 recipe, retrained):** [Google Drive folder](https://drive.google.com/drive/folders/1YHtUqGxxiB3uvblG4h_oOPKKnPfqMUEw?usp=sharing) (`corner_cnn.pt` → `code/weights/`)
- **Heatmap corner head + τ (Part 5):** [Google Drive folder](https://drive.google.com/drive/folders/1YHtUqGxxiB3uvblG4h_oOPKKnPfqMUEw?usp=sharing) (`corner_heatmap.pt` → `code/weights/`)

## P5.9 Use of generative AI (Part 5)

Claude (Claude Code) wrote the Part 5 scripts (heatmap head, evaluation, annotation tool, figures), ran the experiments, found the filtered Part 4 validation sample and the `minAreaRect` size bias, and drafted this section, including the P5.5 extension (memory, EKF, camera-model fit, ablation) and the PX4/Gazebo setup. **My contributions:** I chose the confidence head as the improvement and decided to add hand-annotated ground truth to the test evaluation. I annotated all 138 test frames myself. I spotted that the Part 4 validation numbers came from the classical teacher, which started the investigation in P5.4(a–b). I agreed to keep τ fixed rather than re-tune it after seeing test results. I asked for the course memory, EKF and closed-loop work to complete the Part 1 architecture, chose PX4 + Gazebo as the replacement simulator, and approved reusing the UAV-ND team autopilot code with credit. For the closed-loop work (P5.6), Claude built the Gazebo course generator, the AI-GP-protocol bridge and referee, and the pilot, and ran and debugged the flights. I directed it: I watched the live runs and reported failures, asked for timed laps and higher speeds, and asked for the 20-gate course, the generalization test on new maps, and the compact technical map. I reviewed the numbers, figures and text before submission.
