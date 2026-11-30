# CalibraX — Multi-Sensor Calibration Playground

CalibraX is an interactive engineering demo for LiDAR-to-camera extrinsic calibration. Adjust six pose offsets, inspect the projected point cloud against ideal camera observations, and fit the offsets with a bounded nonlinear optimizer.

## Features

- Deterministic ground plane and three cuboid obstacles at 10 m, 25 m, and 50 m.
- Live 3D LiDAR scene and 2D camera projection with range-coded ground truth.
- Roll, pitch, yaw, and camera-frame translation controls.
- Reprojection, pose-offset, and valid-point metrics.
- Six-parameter SciPy calibration with before/after RMSE and recovered offsets.
- No sensor drivers, datasets, or non-synthetic inputs.

## Mathematical foundations

### Coordinate frames

The LiDAR frame is right-handed: \(X_L\) forward, \(Y_L\) left, \(Z_L\) up. The camera frame is \(X_C\) right, \(Y_C\) down, \(Z_C\) forward. The nominal axis conversion is

\[
R_0 =
\begin{bmatrix}
0 & -1 & 0\\
0 & 0 & -1\\
1 & 0 & 0
\end{bmatrix},
\qquad
(X_C,Y_C,Z_C)=(-Y_L,-Z_L,X_L).
\]

The six UI parameters are \([\phi,\theta,\psi,t_x,t_y,t_z]\): roll, pitch, and yaw in degrees in the UI (radians internally), followed by translation in metres. SciPy's lowercase `xyz` Euler convention is used. A perturbation is defined in camera coordinates and composed on the left:

\[
T_{CL}=T_{\text{perturb}}(\phi,\theta,\psi,t_x,t_y,t_z)\,T_0.
\]

Consequently, a zero perturbation equals the nominal conversion. Translation is in camera axes (right, down, forward), rather than LiDAR axes.

### Camera model and objective

The image is 1280 × 720 pixels and uses \(f_x=f_y=800\) px, \(c_x=640\), and \(c_y=360\):

\[
K =
\begin{bmatrix}
800 & 0 & 640\\
0 & 800 & 360\\
0 & 0 & 1
\end{bmatrix},
\qquad
u=f_xX_C/Z_C+c_x,\quad v=f_yY_C/Z_C+c_y.
\]

The optimizer minimizes mean squared 2D reprojection residual over known synthetic LiDAR-to-pixel correspondences. RMSE is the square root of the mean squared 2D Euclidean residual in pixels. Points with nonpositive camera depth receive a large finite objective penalty; bounded parameters prevent implausible search excursions. The known truth is the unperturbed nominal transform.

## Architecture

```mermaid
flowchart LR
    A[data_gen.py<br/>deterministic scene & correspondences] --> B[geometry.py<br/>frames, transforms & projection]
    B --> C[app.py<br/>Streamlit dashboard & Plotly views]
    A --> D[optimizer.py<br/>bounded six-parameter fit]
    B --> D
    D --> C
```

| File | Responsibility |
|---|---|
| `geometry.py` | Intrinsics, nominal frame conversion, perturbations, transforms, projection, and geometry self-tests. |
| `data_gen.py` | Ground plane, cuboids, deterministic synthetic returns, and ideal image correspondences. |
| `optimizer.py` | Bounded SciPy optimization and reprojection RMSE calculation. |
| `app.py` | Streamlit controls, calibration metrics, and Plotly visualizations. |
| `requirements.txt` | Runtime dependencies. |

## Install and launch locally

From the repository root, use Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run calibrax/app.py
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Example calibration workflow

1. Start the app and note the zero-offset reprojection RMSE.
2. Change roll, pitch, yaw, or translation in the sidebar. Compare the orange current projections with the cyan/blue ground truth.
3. Use the pixel-displacement-versus-range plot to inspect how rotation error grows with distance.
4. Click **Auto-calibrate**. The app fits all six parameters against known synthetic correspondences and displays initial/final RMSE, reduction, and the recovered perturbation.
5. Click **Reset** to return to the nominal transform.

## Streamlit Community Cloud deployment

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app** and select this repository and branch.
3. Set **Main file path** to `calibrax/app.py`.
4. Leave the dependency file at the repository root (`requirements.txt`); it contains only NumPy, SciPy, Streamlit, and Plotly.
5. Select **Deploy**. The app requires no secrets or external data.

## Limitations and future improvements

This is a controlled synthetic demonstration: observations are generated from a known transform, correspondences are exact, and the scene omits realistic occlusion, lens distortion, sensor noise, rolling shutter, and synchronization errors. Its optimizer demonstrates parameter recovery but should not be treated as a field-calibration procedure.

Possible extensions include configurable noise/outliers, alternate scene layouts, robust loss functions, uncertainty estimates, and recorded real sensor data. Real sensor support, distortion models, and ROS integration are intentionally outside this MVP.
