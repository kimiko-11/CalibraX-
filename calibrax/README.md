# CalibraX — Multi-Sensor Calibration Playground

CalibraX is an interactive engineering demo for LiDAR-to-camera extrinsic calibration. Adjust six pose offsets, inspect the projected point cloud against ideal camera observations, and fit the offsets with a bounded nonlinear optimizer. It addresses a practical perception problem: small errors in sensor alignment can move projected points away from their corresponding image features, reducing the reliability of sensor fusion.

## Features

- Deterministic ground plane and three cuboid obstacles at 10 m, 25 m, and 50 m.
- Live 3D LiDAR scene and 2D camera projection with range-coded ground truth.
- Roll, pitch, yaw, and camera-frame translation controls.
- Reprojection, pose-offset, and valid-point metrics.
- Six-parameter SciPy calibration with before/after RMSE and recovered offsets.
- Opt-in Gaussian image-noise control and a five-level calibration robustness experiment.
- Independent-trial Monte Carlo evaluation with summary statistics and uncertainty bars.
- A beginner-friendly basics page with a live 3D-position-to-pixel explorer.
- No sensor drivers, datasets, or non-synthetic inputs.

## Mathematical foundations

### Coordinate frames

The LiDAR frame is right-handed: $X_L$ forward, $Y_L$ left, and $Z_L$ up. The camera frame is $X_C$ right, $Y_C$ down, and $Z_C$ forward. The nominal axis conversion is:

$$
R_0 =
\begin{bmatrix}
0 & -1 & 0\\
0 & 0 & -1\\
1 & 0 & 0
\end{bmatrix},
\qquad
(X_C,Y_C,Z_C)=(-Y_L,-Z_L,X_L).
$$

The six UI parameters are $[\phi,\theta,\psi,t_x,t_y,t_z]$: roll, pitch, and yaw in degrees in the UI (radians internally), followed by translation in metres. SciPy's lowercase `xyz` Euler convention is used. A perturbation is defined in camera coordinates and composed on the left:

$$
T_{CL}=T_{\text{perturb}}(\phi,\theta,\psi,t_x,t_y,t_z)\,T_0.
$$

Consequently, a zero perturbation equals the nominal conversion. Translation is in camera axes (right, down, forward), rather than LiDAR axes.

### Camera model and objective

The image is 1280 × 720 pixels and uses $f_x=f_y=800$ px, with principal point $c_x=640$ and $c_y=360$:

$$
K =
\begin{bmatrix}
800 & 0 & 640\\
0 & 800 & 360\\
0 & 0 & 1
\end{bmatrix},
\qquad
u=f_xX_C/Z_C+c_x,\quad v=f_yY_C/Z_C+c_y.
$$

The optimizer minimizes mean squared 2D reprojection residual over known synthetic LiDAR-to-pixel correspondences. RMSE is the square root of the mean squared 2D Euclidean residual in pixels. A finite depth barrier keeps candidate projections in front of the camera; bounded parameters prevent implausible search excursions. The known truth is the unperturbed nominal transform.

## Noise robustness experiment

The sidebar's **Gaussian noise σ** control adds optional measurement noise to the clean camera observations. The default is **0 px**, which leaves the existing calibration experience unchanged. For each point, independent horizontal and vertical measurement errors are sampled as

$$
\epsilon_u,\epsilon_v\sim\mathcal{N}(0,\sigma^2),\qquad
(u_{\text{obs}},v_{\text{obs}})=(u_{\text{clean}}+\epsilon_u,\ v_{\text{clean}}+\epsilon_v).
$$

Noisy observations are kept separate from the clean projections and generated deterministically with seed `2026`; rerunning the Streamlit app does not change them. The 2D view uses cyan/blue for clean references, gold for noisy observations, and orange crosses for the current calibration.

Click **Run noise experiment** in the dedicated dashboard section to evaluate **0.0, 0.5, 1.0, 1.5, and 2.0 px** standard deviation. Every run uses the same fixed seed and same nonzero initial perturbation: roll/pitch/yaw = 2.0°/−1.5°/2.5°, translation = (0.25, −0.18, 0.30) m. The optimizer is unchanged and fits each level against its generated observations. Results include final reprojection RMSE, recovered six parameters, optimizer status, and execution time.

Rotation recovery error is the angle of the relative rotation $R_{\text{est}}R_{\text{truth}}^\mathsf{T}$, calculated from its rotation matrix; it is not an Euler-angle difference. Translation recovery error is $\|t_{\text{est}}-t_{\text{truth}}\|_2$. The experiment compares each fitted transform to the unchanged nominal ground-truth transform. **Run noise experiment** executes all five fits; changing sliders does not launch them. Use **Reset experiment results** to clear the last completed run.

Measurement noise perturbs correspondences and limits how precisely a calibration can be recovered, even when the geometric model is otherwise exact. This remains a controlled synthetic experiment: Gaussian image noise alone does not model real camera detection errors, LiDAR measurement noise, outliers, lens effects, occlusion, or synchronization. Its results are not a claim about real-world sensor calibration performance.

## Monte Carlo robustness evaluation

A single noise realization can make a calibration look unusually good or poor by chance. The separate **Monte Carlo Robustness Evaluation** repeats the existing calibration over independent Gaussian observation-noise draws, estimating both average recovery accuracy and trial-to-trial variability.

The evaluation uses the same five standard deviations—**0.0, 0.5, 1.0, 1.5, and 2.0 px**—and defaults to **30 trials per level** (150 optimization runs total). Each trial uses the same fixed nonzero initial perturbation and unchanged scene/nominal ground truth. Independent child seeds are reproducibly derived from master seed **2026** using NumPy `SeedSequence`; entering the same trial count and master seed reproduces the same observations and calibration results. Measured execution times naturally vary between runs.

Click **Run Monte Carlo Experiment** to begin; it is not started by changing a widget or rerunning the page. Trial count and master seed are configurable. The most recently completed results and the exact configuration used remain displayed if the controls are changed; **Reset Monte Carlo results** clears them. The progress bar advances as each calibration finishes. A detailed table can be expanded to inspect all individual trials.

For each noise level, means are computed over successful finite calibration results only. Standard deviations use the sample definition (`ddof=1`) when at least two trials succeed. With one successful trial, the mean is shown and standard deviation is undefined; with no successful trials, accuracy statistics are shown as unavailable, while failed-run count and success rate remain visible. Mean execution time averages all attempted trials, including failures.

The three charts show mean reprojection RMSE, mean relative-rotation angle, and mean translation error versus noise level, each with ±1 sample standard deviation. Rotation error uses the angle extracted from $R_{\text{est}}R_{\text{truth}}^\mathsf{T}$; translation error is the Euclidean difference of the transform translation vectors. These statistics characterize only this synthetic scene and noise model, not expected field performance.

### Example executed result

The following is from a genuine 150-optimization run on the generated scene with 30 trials per level and master seed 2026. All 150 fits succeeded. Times are measured on the local test environment and will vary.

| Noise σ (px) | Success | Mean RMSE ± SD (px) | Mean rotation error ± SD (°) | Mean translation error ± SD (m) | Mean time (s) |
|---:|:---:|---:|---:|---:|---:|
| 0.0 | 30/30 | 0.000006 ± 0.000000 | 0.000001 ± 0.000000 | 0.000000 ± 0.000000 | 0.143 |
| 0.5 | 30/30 | 0.706645 ± 0.010590 | 0.003373 ± 0.001849 | 0.001157 ± 0.000661 | 0.098 |
| 1.0 | 30/30 | 1.409720 ± 0.019524 | 0.005618 ± 0.003472 | 0.002443 ± 0.001386 | 0.096 |
| 1.5 | 30/30 | 2.117647 ± 0.027652 | 0.012016 ± 0.005454 | 0.003452 ± 0.001297 | 0.176 |
| 2.0 | 30/30 | 2.826398 ± 0.038429 | 0.015117 ± 0.007828 | 0.005099 ± 0.002064 | 0.099 |

## Architecture

```mermaid
flowchart LR
    A[data_gen.py<br/>deterministic scene & correspondences] --> B[geometry.py<br/>frames, transforms & projection]
    B --> C[app.py<br/>Streamlit dashboard & Plotly views]
    A --> D[optimizer.py<br/>bounded six-parameter fit]
    B --> D
    D --> C
    A --> E[noise_experiment.py<br/>seeded trials & recovery statistics]
    D --> E
    E --> C
```

| File | Responsibility |
|---|---|
| `geometry.py` | Intrinsics, nominal frame conversion, perturbations, transforms, projection, and geometry self-tests. |
| `data_gen.py` | Ground plane, cuboids, deterministic synthetic returns, and ideal image correspondences. |
| `optimizer.py` | Bounded SciPy optimization and reprojection RMSE calculation. |
| `noise_experiment.py` | Seeded Gaussian observations, relative-pose error metrics, single-run sweep, and Monte Carlo statistics. |
| `app.py` | Streamlit multipage navigation and shared page configuration. |
| `simulator.py` | Calibration controls, diagnostics, experiments, and Plotly visualizations. |
| `pages/1_Learn_the_Basics.py` | Story-led introduction to LiDAR, coordinate frames, camera pixels, and calibration, with an interactive projection demo. |
| `requirements.txt` | Runtime dependencies. |

## Install and launch locally

Use Python 3.10 or later.

### Linux and macOS

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run calibrax/app.py
```

Use **Learn the Basics** in the app navigation for the introductory lesson, then
choose **LiDAR ↔ Camera Extrinsic Calibration** to open the simulator.

### Windows

From the repository root in PowerShell or Command Prompt:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run calibrax/app.py
```

## Example calibration workflow

1. Start the app and note the zero-offset reprojection RMSE.
2. Change roll, pitch, yaw, or translation in the sidebar. Compare the orange current projections with the cyan/blue ground truth.
3. Use the pixel-displacement-versus-range plot to inspect the range dependence. For points on the same ray, a pure rotation produces approximately the same pixel shift at each range; translation errors have a larger pixel effect nearby.
4. Click **Auto-calibrate**. The app fits all six parameters against known synthetic correspondences and displays initial/final RMSE, reduction, and the recovered perturbation.
5. Click **Reset** to return to the nominal transform.
6. To explore measurement noise, select a sidebar noise level and compare clean/noisy projections. In **Noise Robustness Experiment**, click **Run noise experiment** to run the reproducible five-level sweep and inspect its charts and table.
7. In **Monte Carlo Robustness Evaluation**, set the trial count and master seed if desired, then click **Run Monte Carlo Experiment**. Review the mean ± sample standard deviation plots and summary table; expand trial details for individual fits.

## Streamlit Community Cloud deployment

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app** and select this repository and branch.
3. Set **Main file path** to `calibrax/app.py`.
4. Leave the dependency file at the repository root (`requirements.txt`); it contains only NumPy, SciPy, Streamlit, and Plotly.
5. Select **Deploy**. The app requires no secrets or external data.

## Limitations and future improvements

This is a controlled synthetic demonstration: clean observations are projected from a known transform with exact correspondences, and the experiment adds only independent Gaussian image-coordinate noise. The scene omits realistic occlusion, lens distortion, LiDAR measurement noise, outliers, rolling shutter, and synchronization errors. Its optimizer demonstrates parameter recovery but should not be treated as a field-calibration procedure.

Possible extensions include configurable noise/outliers, alternate scene layouts, robust loss functions, uncertainty estimates, and recorded real sensor data. Real sensor support, distortion models, and ROS integration are intentionally outside this MVP.
