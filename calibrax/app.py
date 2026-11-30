"""Interactive Streamlit LiDAR-to-camera calibration playground."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from data_gen import generate_scene
from geometry import (
    CAMERA_MATRIX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NOMINAL_TRANSFORM,
    lidar_to_camera_transform,
    project_camera_points,
    transform_points,
)
from optimizer import calibrate_extrinsics

st.set_page_config(
    page_title="CalibraX | Extrinsic Calibration",
    page_icon="⌖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #10151b; color: #e7eef5; }
    [data-testid="stSidebar"] { background: #151d25; border-right: 1px solid #263541; }
    [data-testid="stHeader"] { background: rgba(16, 21, 27, 0.92); }
    h1, h2, h3 { color: #edf5fb; letter-spacing: -0.025em; }
    .hero { border: 1px solid #263b49; background: linear-gradient(115deg,#16232d,#121920);
            border-radius: 12px; padding: 1.2rem 1.45rem; margin-bottom: 1rem; }
    .eyebrow { color: #55c5d8; font-size: .73rem; font-weight: 700; letter-spacing: .15em; }
    .subtle { color: #9aabb8; }
    .section-label { color: #70c8d7; font-size: .75rem; font-weight: 700; letter-spacing: .12em;
                     margin: .4rem 0 .25rem; }
    div[data-testid="stMetric"] { background: #151e26; border: 1px solid #263541;
                                  padding: .8rem 1rem; border-radius: 9px; }
    div[data-testid="stMetricLabel"] { color: #9aabb8; }
    div[data-testid="stMetricValue"] { color: #ecf6fa; }
    .stButton button[kind="primary"] { background: #147d91; border-color: #147d91; }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_PARAMETERS = np.zeros(6, dtype=float)


@st.cache_data
def load_scene() -> dict[str, np.ndarray]:
    return generate_scene(seed=17)


def session_parameters() -> np.ndarray:
    if "calibration_parameters" not in st.session_state:
        st.session_state.calibration_parameters = DEFAULT_PARAMETERS.copy()
    return np.asarray(st.session_state.calibration_parameters, dtype=float)


def parameter_from_controls() -> np.ndarray:
    return np.array(
        [
            np.deg2rad(st.session_state.roll),
            np.deg2rad(st.session_state.pitch),
            np.deg2rad(st.session_state.yaw),
            st.session_state.translation_x,
            st.session_state.translation_y,
            st.session_state.translation_z,
        ],
        dtype=float,
    )


def reset_calibration() -> None:
    st.session_state.calibration_parameters = DEFAULT_PARAMETERS.copy()
    for key in ("roll", "pitch", "yaw", "translation_x", "translation_y", "translation_z"):
        st.session_state[key] = 0.0
    st.session_state.pop("last_optimization", None)


def run_calibration() -> None:
    initial = parameter_from_controls()
    with st.spinner("Optimizing six extrinsic parameters…"):
        st.session_state.last_optimization = calibrate_extrinsics(
            scene["lidar_correspondences"], scene["pixels"], initial
        )
    optimized = np.asarray(st.session_state.last_optimization["parameters"])
    st.session_state.calibration_parameters = optimized
    for key, value in zip(("roll", "pitch", "yaw"), np.rad2deg(optimized[:3])):
        st.session_state[key] = float(value)
    for key, value in zip(
        ("translation_x", "translation_y", "translation_z"), optimized[3:]
    ):
        st.session_state[key] = float(value)


def format_parameters(parameters: np.ndarray) -> str:
    degrees = np.rad2deg(parameters[:3])
    return (
        f"roll {degrees[0]:+.3f}° · pitch {degrees[1]:+.3f}° · "
        f"yaw {degrees[2]:+.3f}° · X {parameters[3]:+.3f} m · "
        f"Y {parameters[4]:+.3f} m · Z {parameters[5]:+.3f} m"
    )


def camera_figure(
    gt_pixels: np.ndarray,
    projected_pixels: np.ndarray,
    projected_valid: np.ndarray,
    points: np.ndarray,
) -> go.Figure:
    visible_gt = np.all(np.isfinite(gt_pixels), axis=1)
    figure = go.Figure()
    ranges = np.linalg.norm(points[:, :2], axis=1)
    figure.add_trace(
        go.Scattergl(
            x=gt_pixels[visible_gt, 0],
            y=gt_pixels[visible_gt, 1],
            mode="markers",
            name="Ground truth",
            marker={
                "color": ranges[visible_gt],
                "colorscale": [[0, "#56d3e2"], [1, "#3683ba"]],
                "cmin": 0,
                "cmax": 60,
                "size": 6,
                "opacity": 0.75,
                "colorbar": {
                    "title": "Range (m)",
                    "thickness": 9,
                    "len": 0.65,
                    "tickfont": {"color": "#a7bac7"},
                    "titlefont": {"color": "#a7bac7"},
                },
            },
            hovertemplate="Ground truth<br>u=%{x:.1f}px, v=%{y:.1f}px<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scattergl(
            x=projected_pixels[projected_valid, 0],
            y=projected_pixels[projected_valid, 1],
            mode="markers",
            name="Current calibration",
            marker={
                "color": "#ff9d59",
                "size": 5,
                "symbol": "x",
                "opacity": 0.88,
            },
            hovertemplate="Calibrated projection<br>u=%{x:.1f}px, v=%{y:.1f}px<extra></extra>",
        )
    )
    figure.update_layout(
        height=420,
        margin={"l": 12, "r": 18, "t": 12, "b": 12},
        paper_bgcolor="#121920",
        plot_bgcolor="#10151b",
        font={"color": "#dce8ee", "family": "Inter, sans-serif", "size": 11},
        legend={"orientation": "h", "y": 1.08, "x": 0.02},
        xaxis={
            "title": "Image u (px)",
            "range": [0, IMAGE_WIDTH],
            "gridcolor": "#26333c",
            "zeroline": False,
        },
        yaxis={
            "title": "Image v (px)",
            "range": [IMAGE_HEIGHT, 0],
            "gridcolor": "#26333c",
            "zeroline": False,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )
    return figure


def add_box(figure: go.Figure, center: tuple[float, float, float], size: tuple[float, float, float], color: str, name: str) -> None:
    center_array = np.asarray(center)
    half = np.asarray(size) / 2.0
    corners = np.array(
        [
            center_array + half * np.array([x, y, z])
            for x in (-1, 1)
            for y in (-1, 1)
            for z in (-1, 1)
        ],
        dtype=float,
    )
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    x_values, y_values, z_values = [], [], []
    for start, end in edges:
        x_values.extend([corners[start, 0], corners[end, 0], None])
        y_values.extend([corners[start, 1], corners[end, 1], None])
        z_values.extend([corners[start, 2], corners[end, 2], None])
    figure.add_trace(
        go.Scatter3d(
            x=x_values,
            y=y_values,
            z=z_values,
            mode="lines",
            name=name,
            line={"color": color, "width": 4},
            hoverinfo="name",
        )
    )


def frame_traces(
    figure: go.Figure, transform: np.ndarray, name: str, colors: tuple[str, str, str]
) -> None:
    origin = transform[:3, 3]
    axes = transform[:3, :3] @ np.eye(3) * 2.8
    for index, color in enumerate(colors):
        endpoint = origin + axes[:, index]
        figure.add_trace(
            go.Scatter3d(
                x=[origin[0], endpoint[0]],
                y=[origin[1], endpoint[1]],
                z=[origin[2], endpoint[2]],
                mode="lines+markers",
                name=f"{name} {'XYZ'[index]}",
                line={"color": color, "width": 5},
                marker={"size": [2, 4]},
                showlegend=index == 0,
            )
        )


def scene_figure(scene: dict[str, np.ndarray], parameters: np.ndarray) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Surface(
            x=np.linspace(0, 62, 2),
            y=np.linspace(-19, 19, 2),
            z=np.zeros((2, 2)),
            colorscale=[[0, "#17242b"], [1, "#17242b"]],
            showscale=False,
            opacity=0.5,
            name="Ground plane",
            hoverinfo="skip",
        )
    )
    specs = (
        ((10.0, 0.0, 1.25), (2.4, 2.0, 2.5), "#51c5d4", "Obstacle · 10 m"),
        ((25.0, 2.5, 1.8), (3.0, 2.4, 3.6), "#4e9fbd", "Obstacle · 25 m"),
        ((50.0, -3.0, 2.2), (4.0, 3.0, 4.4), "#38718e", "Obstacle · 50 m"),
    )
    for center, size, color, name in specs:
        add_box(figure, center, size, color, name)
    ground = scene["ground_points"]
    figure.add_trace(
        go.Scatter3d(
            x=ground[::7, 0],
            y=ground[::7, 1],
            z=ground[::7, 2],
            mode="markers",
            name="Ground returns",
            marker={"color": "#526672", "size": 1.8, "opacity": 0.45},
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=scene["obstacle_points"][:, 0],
            y=scene["obstacle_points"][:, 1],
            z=scene["obstacle_points"][:, 2],
            mode="markers",
            name="LiDAR returns",
            marker={"color": "#76d5dd", "size": 2.4, "opacity": 0.72},
        )
    )
    frame_traces(
        figure,
        np.eye(4),
        "LiDAR frame",
        ("#f16f6f", "#75d895", "#689fe8"),
    )
    camera_origin = np.array([0.0, 0.0, 0.0])
    camera_rotation_lidar = NOMINAL_TRANSFORM[:3, :3].T
    camera_transform = np.eye(4)
    camera_transform[:3, :3] = camera_rotation_lidar
    frame_traces(
        figure,
        camera_transform,
        "Camera frame",
        ("#ffae69", "#e5d36e", "#c58df0"),
    )
    current_transform = lidar_to_camera_transform(parameters)
    current_camera_origin_lidar = -current_transform[:3, :3].T @ current_transform[:3, 3]
    perturbed_camera_transform = np.eye(4)
    perturbed_camera_transform[:3, :3] = current_transform[:3, :3].T
    perturbed_camera_transform[:3, 3] = current_camera_origin_lidar
    frame_traces(
        figure,
        perturbed_camera_transform,
        "Perturbed camera",
        ("#ff9d59", "#ffcb68", "#e87659"),
    )
    figure.update_layout(
        height=480,
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        paper_bgcolor="#121920",
        scene={
            "bgcolor": "#121920",
            "xaxis": {"title": "X forward (m)", "gridcolor": "#2b3942", "color": "#9aabb8"},
            "yaxis": {"title": "Y left (m)", "gridcolor": "#2b3942", "color": "#9aabb8"},
            "zaxis": {"title": "Z up (m)", "gridcolor": "#2b3942", "color": "#9aabb8"},
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.75, "y": -1.9, "z": 1.45}},
        },
        legend={"orientation": "h", "y": -0.08, "font": {"size": 9}},
        font={"color": "#dce8ee", "family": "Inter, sans-serif"},
    )
    return figure


scene = load_scene()
parameters = session_parameters()

with st.sidebar:
    st.markdown("## ⌖ CalibraX")
    st.caption("EXTRINSIC CALIBRATION LAB")
    st.markdown("---")
    st.markdown('<div class="section-label">ROTATION ERROR · DEGREES</div>', unsafe_allow_html=True)
    st.slider("Roll", -8.0, 8.0, float(np.rad2deg(parameters[0])), 0.1, key="roll")
    st.slider("Pitch", -8.0, 8.0, float(np.rad2deg(parameters[1])), 0.1, key="pitch")
    st.slider("Yaw", -8.0, 8.0, float(np.rad2deg(parameters[2])), 0.1, key="yaw")
    st.markdown('<div class="section-label">TRANSLATION ERROR · METRES</div>', unsafe_allow_html=True)
    st.slider("X · right", -2.0, 2.0, float(parameters[3]), 0.02, key="translation_x")
    st.slider("Y · down", -2.0, 2.0, float(parameters[4]), 0.02, key="translation_y")
    st.slider("Z · forward", -2.0, 2.0, float(parameters[5]), 0.02, key="translation_z")
    current = parameter_from_controls()
    if not np.allclose(current, parameters):
        st.session_state.calibration_parameters = current
        parameters = current
    st.markdown("---")
    reset_column, optimize_column = st.columns(2)
    reset_column.button("Reset", use_container_width=True, on_click=reset_calibration)
    optimize_column.button(
        "Auto-calibrate",
        type="primary",
        use_container_width=True,
        on_click=run_calibration,
    )

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">ROBOTICS PERCEPTION · SENSOR ALIGNMENT</div>
      <h1 style="margin:.35rem 0 .25rem">LiDAR ↔ Camera Extrinsic Calibration</h1>
      <div class="subtle">Explore how six small frame errors move 3D returns across the image plane —
      and recover alignment from known synthetic correspondences.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

camera_points = transform_points(
    scene["lidar_correspondences"], lidar_to_camera_transform(parameters)
)
projected_pixels, projected_valid = project_camera_points(
    camera_points, clip_to_image=True
)
residuals = projected_pixels[projected_valid] - scene["pixels"][projected_valid]
rmse = (
    float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    if len(residuals)
    else float("inf")
)
rotation_error = float(np.degrees(np.linalg.norm(parameters[:3])))
translation_error = float(np.linalg.norm(parameters[3:]))
visible_count = int(np.count_nonzero(projected_valid))

metric_columns = st.columns(4)
metric_columns[0].metric("Reprojection RMSE", f"{rmse:.2f} px")
metric_columns[1].metric("Rotation offset", f"{rotation_error:.2f}°")
metric_columns[2].metric("Translation offset", f"{translation_error:.3f} m")
metric_columns[3].metric(
    "Visible projected points",
    f"{visible_count} / {len(scene['pixels'])}",
)

projection_column, scene_column = st.columns([1.06, 0.94], gap="medium")
with projection_column:
    st.markdown("### Camera image plane")
    st.caption("Cyan / blue = ground truth · orange × = current transform · color = range")
    st.plotly_chart(
        camera_figure(
            scene["pixels"], projected_pixels, projected_valid, scene["lidar_correspondences"]
        ),
        use_container_width=True,
        config={"displayModeBar": False},
    )
with scene_column:
    st.markdown("### Synthetic LiDAR scene")
    st.caption("X forward · Y left · Z up · camera axes shown at the sensor origin")
    st.plotly_chart(
        scene_figure(scene, parameters),
        use_container_width=True,
        config={"displayModeBar": False},
    )

st.markdown("### Calibration diagnostics")
diagnostic_left, diagnostic_right = st.columns([1.05, 0.95], gap="medium")
with diagnostic_left:
    distances = np.linalg.norm(scene["lidar_correspondences"][:, :2], axis=1)
    displacement = np.full(len(distances), np.nan)
    finite_both = projected_valid & np.all(np.isfinite(scene["pixels"]), axis=1)
    displacement[finite_both] = np.linalg.norm(
        projected_pixels[finite_both] - scene["pixels"][finite_both], axis=1
    )
    displacement_figure = go.Figure(
        go.Scattergl(
            x=distances[finite_both],
            y=displacement[finite_both],
            mode="markers",
            marker={"color": "#ff9d59", "size": 6, "opacity": 0.7},
            name="Pixel displacement",
            hovertemplate="Range %{x:.1f} m<br>Displacement %{y:.1f} px<extra></extra>",
        )
    )
    displacement_figure.update_layout(
        height=270,
        margin={"l": 10, "r": 10, "t": 12, "b": 10},
        paper_bgcolor="#121920",
        plot_bgcolor="#10151b",
        font={"color": "#dce8ee"},
        xaxis={"title": "Point range (m)", "gridcolor": "#26333c"},
        yaxis={"title": "Pixel displacement (px)", "gridcolor": "#26333c", "rangemode": "tozero"},
    )
    st.plotly_chart(
        displacement_figure, use_container_width=True, config={"displayModeBar": False}
    )
with diagnostic_right:
    optimization = st.session_state.get("last_optimization")
    if optimization:
        initial_rmse = float(optimization["initial_rmse"])
        final_rmse = float(optimization["final_rmse"])
        reduction = (
            100.0 * (initial_rmse - final_rmse) / initial_rmse
            if initial_rmse > 1e-12
            else 0.0
        )
        st.markdown("#### Auto-calibration result")
        status_color = "#63d6a5" if optimization["success"] else "#ff9d59"
        st.markdown(
            f"<span style='color:{status_color};font-weight:700'>"
            f"{'CONVERGED' if optimization['success'] else 'STOPPED'}"
            f"</span> · {optimization['iterations']} iterations",
            unsafe_allow_html=True,
        )
        result_metrics = st.columns(3)
        result_metrics[0].metric("Initial RMSE", f"{initial_rmse:.2f} px")
        result_metrics[1].metric("Final RMSE", f"{final_rmse:.4f} px")
        result_metrics[2].metric("Error reduction", f"{reduction:.1f}%")
        st.caption("Optimized perturbation relative to the nominal frame conversion")
        st.code(format_parameters(np.asarray(optimization["parameters"])), language=None)
        st.caption(str(optimization["message"]))
    else:
        st.markdown("#### Auto-calibration")
        st.markdown(
            "<div class='subtle'>Set a nonzero offset with the sidebar, then run "
            "<b>Auto-calibrate</b>. The bounded optimizer fits roll, pitch, yaw, "
            "and translation against the scene's known pixel correspondences.</div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.markdown(
            "**Why range matters**  \n"
            "A rotation changes ray direction, so the resulting pixel shift grows "
            "with distance. A translation has its strongest angular effect on nearby points."
        )

with st.expander("Projection model and conventions"):
    st.markdown(
        r"""
        **Frames.** LiDAR uses \(X\) forward, \(Y\) left, \(Z\) up. Camera uses
        \(X\) right, \(Y\) down, \(Z\) forward. The nominal rotation maps
        \((X_L,Y_L,Z_L)\mapsto(-Y_L,-Z_L,X_L)\).

        **Composition.** A parameter vector \([\phi,\theta,\psi,t_x,t_y,t_z]\)
        applies a camera-frame perturbation on the left:
        \(T_{CL}=T_{\mathrm{perturb}}(\phi,\theta,\psi,t)\,T_{\mathrm{nominal}}\).
        Angles use SciPy's lowercase `xyz` Euler convention; zero parameters
        reproduce the nominal conversion exactly.

        **Intrinsics and projection.**
        \[
        K=\begin{bmatrix}800&0&640\\0&800&360\\0&0&1\end{bmatrix},\quad
        u=800X_C/Z_C+640,\quad v=800Y_C/Z_C+360.
        \]
        **Objective.** Minimize the mean squared 2D residual over known
        LiDAR-to-pixel pairs. Points behind the camera are excluded from live
        image metrics and are assigned a large finite penalty during optimization.
        """
    )
    st.caption(
        f"Image: {IMAGE_WIDTH} × {IMAGE_HEIGHT} px · "
        f"fx={CAMERA_MATRIX[0, 0]:.0f}, fy={CAMERA_MATRIX[1, 1]:.0f} px"
    )
