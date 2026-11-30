"""Interactive Streamlit LiDAR-to-camera calibration playground."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data_gen import generate_scene
from geometry import (
    CAMERA_MATRIX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NOMINAL_TRANSFORM,
    lidar_to_camera_transform,
    project_camera_points,
    rotation_error_degrees,
    transform_points,
)
from learning import render_learning_section
from noise_experiment import (
    EXPERIMENT_INITIAL_PARAMETERS,
    MONTE_CARLO_MASTER_SEED_DEFAULT,
    MONTE_CARLO_TRIALS_DEFAULT,
    NOISE_LEVELS_PX,
    NOISE_RANDOM_SEED,
    add_gaussian_image_noise,
    run_monte_carlo_experiment,
    run_noise_robustness_experiment,
)
from optimizer import calibrate_extrinsics, reprojection_rmse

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
    .st-key-learning-section { background: #192630; border: 1px solid #2b414e;
                               border-radius: 12px; padding: 1rem 1.2rem 1.2rem;
                               margin: .5rem 0 1.5rem; }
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


@st.cache_data
def cached_noisy_observations(clean_pixels: np.ndarray, sigma_px: float) -> np.ndarray:
    return add_gaussian_image_noise(clean_pixels, sigma_px, seed=NOISE_RANDOM_SEED)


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
    sigma_px = float(st.session_state.get("measurement_noise_sigma_px", 0.0))
    observations = cached_noisy_observations(scene["pixels"], sigma_px)
    with st.spinner("Optimizing six extrinsic parameters…"):
        st.session_state.last_optimization = calibrate_extrinsics(
            scene["lidar_correspondences"], observations, initial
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
    clean_pixels: np.ndarray,
    observation_pixels: np.ndarray,
    noise_sigma_px: float,
    projected_pixels: np.ndarray,
    projected_valid: np.ndarray,
    points: np.ndarray,
) -> go.Figure:
    visible_gt = np.all(np.isfinite(clean_pixels), axis=1)
    figure = go.Figure()
    ranges = np.linalg.norm(points[:, :2], axis=1)
    figure.add_trace(
        go.Scattergl(
            x=clean_pixels[visible_gt, 0],
            y=clean_pixels[visible_gt, 1],
            mode="markers",
            name="Clean ground truth",
            marker={
                "color": ranges[visible_gt],
                "colorscale": [[0, "#56d3e2"], [1, "#3683ba"]],
                "cmin": 0,
                "cmax": 60,
                "size": 6,
                "opacity": 0.75,
                "colorbar": {
                    "title": {"text": "Range (m)", "font": {"color": "#a7bac7"}},
                    "thickness": 9,
                    "len": 0.65,
                    "tickfont": {"color": "#a7bac7"},
                },
            },
            hovertemplate="Ground truth<br>u=%{x:.1f}px, v=%{y:.1f}px<extra></extra>",
        )
    )
    if noise_sigma_px > 0:
        visible_observations = (
            np.all(np.isfinite(observation_pixels), axis=1)
            & (observation_pixels[:, 0] >= 0)
            & (observation_pixels[:, 0] < IMAGE_WIDTH)
            & (observation_pixels[:, 1] >= 0)
            & (observation_pixels[:, 1] < IMAGE_HEIGHT)
        )
        figure.add_trace(
            go.Scattergl(
                x=observation_pixels[visible_observations, 0],
                y=observation_pixels[visible_observations, 1],
                mode="markers",
                name=f"Noisy observations · σ={noise_sigma_px:.1f}px",
                marker={
                    "color": "#eed16b",
                    "size": 6,
                    "symbol": "circle-open",
                    "opacity": 0.9,
                },
                hovertemplate="Noisy observation<br>u=%{x:.1f}px, v=%{y:.1f}px<extra></extra>",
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


def monte_carlo_metric_figure(
    summaries: list[dict[str, object]],
    mean_key: str,
    std_key: str,
    y_title: str,
    color: str,
) -> go.Figure:
    means = [float(row[mean_key]) for row in summaries]
    standard_deviations = [float(row[std_key]) for row in summaries]
    figure = go.Figure(
        go.Scatter(
            x=[row["noise_sigma_px"] for row in summaries],
            y=[value if np.isfinite(value) else None for value in means],
            error_y={
                "type": "data",
                "array": [
                    value if np.isfinite(value) else None
                    for value in standard_deviations
                ],
                "visible": True,
                "color": color,
                "thickness": 1.5,
                "width": 4,
            },
            mode="lines+markers",
            marker={"color": color, "size": 9},
            line={"color": color, "width": 2},
            hovertemplate=f"Noise σ=%{{x:.1f}}px<br>{y_title}=%{{y:.4f}}<extra></extra>",
        )
    )
    figure.update_layout(
        height=300,
        margin={"l": 12, "r": 12, "t": 12, "b": 12},
        paper_bgcolor="#121920",
        plot_bgcolor="#10151b",
        font={"color": "#dce8ee"},
        showlegend=False,
        xaxis={"title": "Gaussian noise σ (px)", "gridcolor": "#26333c"},
        yaxis={"title": y_title, "gridcolor": "#26333c", "rangemode": "tozero"},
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
    for key, value in zip(
        ("roll", "pitch", "yaw", "translation_x", "translation_y", "translation_z"),
        (*np.rad2deg(parameters[:3]), *parameters[3:]),
    ):
        st.session_state.setdefault(key, float(value))
    st.markdown('<div class="section-label">ROTATION ERROR · DEGREES</div>', unsafe_allow_html=True)
    st.slider("Roll", -8.0, 8.0, step=0.1, key="roll")
    st.slider("Pitch", -8.0, 8.0, step=0.1, key="pitch")
    st.slider("Yaw", -8.0, 8.0, step=0.1, key="yaw")
    st.markdown('<div class="section-label">TRANSLATION ERROR · METRES</div>', unsafe_allow_html=True)
    st.slider("X · right", -2.0, 2.0, step=0.02, key="translation_x")
    st.slider("Y · down", -2.0, 2.0, step=0.02, key="translation_y")
    st.slider("Z · forward", -2.0, 2.0, step=0.02, key="translation_z")
    st.markdown('<div class="section-label">CAMERA OBSERVATION NOISE</div>', unsafe_allow_html=True)
    st.selectbox(
        "Gaussian noise σ",
        options=NOISE_LEVELS_PX,
        index=0,
        format_func=lambda value: f"{value:.1f} px",
        key="measurement_noise_sigma_px",
    )
    current = parameter_from_controls()
    if not np.allclose(current, parameters):
        st.session_state.calibration_parameters = current
        parameters = current
    st.markdown("---")
    reset_column, optimize_column = st.columns(2)
    reset_column.button("Reset", width="stretch", on_click=reset_calibration)
    optimize_column.button(
        "Auto-calibrate",
        type="primary",
        width="stretch",
        on_click=run_calibration,
    )

measurement_noise_sigma_px = float(
    st.session_state.get("measurement_noise_sigma_px", 0.0)
)
observations = cached_noisy_observations(
    scene["pixels"], measurement_noise_sigma_px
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

render_learning_section()
st.page_link(
    Path(__file__).resolve().parent / "pages" / "1_Learn_the_Basics.py",
    label="New here? Learn the basics",
    icon=":material/school:",
)

camera_points = transform_points(
    scene["lidar_correspondences"], lidar_to_camera_transform(parameters)
)
projected_pixels, projected_valid = project_camera_points(
    camera_points, clip_to_image=True
)
rmse = reprojection_rmse(
    scene["lidar_correspondences"], observations, parameters
)
rotation_error = rotation_error_degrees(parameters)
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
    st.caption(
        "Cyan / blue = clean reference · gold = noisy observations · "
        "orange × = current transform · color = range"
    )
    st.plotly_chart(
        camera_figure(
            scene["pixels"],
            observations,
            measurement_noise_sigma_px,
            projected_pixels,
            projected_valid,
            scene["lidar_correspondences"],
        ),
        width="stretch",
        config={"displayModeBar": False},
    )
with scene_column:
    st.markdown("### Synthetic LiDAR scene")
    st.caption("X forward · Y left · Z up · camera axes shown at the sensor origin")
    st.plotly_chart(
        scene_figure(scene, parameters),
        width="stretch",
        config={"displayModeBar": False},
    )

st.markdown("### Calibration diagnostics")
diagnostic_left, diagnostic_right = st.columns([1.05, 0.95], gap="medium")
with diagnostic_left:
    distances = np.linalg.norm(scene["lidar_correspondences"][:, :2], axis=1)
    displacement = np.full(len(distances), np.nan)
    finite_both = projected_valid & np.all(np.isfinite(observations), axis=1)
    displacement[finite_both] = np.linalg.norm(
        projected_pixels[finite_both] - observations[finite_both], axis=1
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
        displacement_figure, width="stretch", config={"displayModeBar": False}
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
            "**Range dependence**  \n"
            "For points on the same ray, a pure rotation produces approximately "
            "the same pixel shift at every range. Translation produces larger "
            "pixel shifts nearby; this plot reflects the current combined offsets "
            "and scene geometry."
        )

st.markdown("## Noise Robustness Experiment")
st.markdown(
    "Measure how reproducible Gaussian image-coordinate noise affects recovery. "
    "Each noise level uses the same fixed six-DoF starting perturbation and seed; "
    "the experiment runs only when requested."
)
st.caption(
    "Noise model: independent εu, εv ~ N(0, σ²), seed "
    f"{NOISE_RANDOM_SEED}. Rotation error is the angle of "
    "R_est R_truthᵀ; translation error is the Euclidean transform-translation difference."
)
experiment_run_column, experiment_reset_column = st.columns([1, 1])
run_experiment_clicked = experiment_run_column.button(
    "Run noise experiment", type="primary", key="run_noise_experiment"
)
reset_experiment_clicked = experiment_reset_column.button(
    "Reset experiment results", key="reset_noise_experiment"
)
if run_experiment_clicked:
    with st.spinner("Running five reproducible calibration experiments…"):
        st.session_state.noise_experiment_results = run_noise_robustness_experiment(
            scene["lidar_correspondences"],
            scene["pixels"],
            seed=NOISE_RANDOM_SEED,
            initial_parameters=EXPERIMENT_INITIAL_PARAMETERS,
        )
        st.session_state.noise_experiment_timestamp = datetime.now().astimezone().strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        )
elif reset_experiment_clicked:
    st.session_state.pop("noise_experiment_results", None)
    st.session_state.pop("noise_experiment_timestamp", None)

experiment_results = st.session_state.get("noise_experiment_results")
if experiment_results:
    successful_runs = sum(bool(row["success"]) for row in experiment_results)
    st.info(
        f"Latest completed run: {st.session_state.noise_experiment_timestamp} · "
        f"{successful_runs}/{len(experiment_results)} optimizations succeeded."
    )
    if successful_runs < len(experiment_results):
        st.warning(
            "Some optimizations failed. Their status remains failed and their "
            "error details are retained below."
        )

    rmse_figure = go.Figure(
        go.Scatter(
            x=[row["noise_sigma_px"] for row in experiment_results],
            y=[row["final_rmse_px"] for row in experiment_results],
            mode="lines+markers",
            marker={"color": "#64cbd5", "size": 9},
            line={"color": "#64cbd5", "width": 2},
            name="Final reprojection RMSE",
            hovertemplate="Noise σ=%{x:.1f}px<br>RMSE=%{y:.3f}px<extra></extra>",
        )
    )
    rmse_figure.update_layout(
        height=300,
        margin={"l": 12, "r": 12, "t": 12, "b": 12},
        paper_bgcolor="#121920",
        plot_bgcolor="#10151b",
        font={"color": "#dce8ee"},
        xaxis={"title": "Image noise σ (px)", "gridcolor": "#26333c"},
        yaxis={"title": "Final RMSE (px)", "gridcolor": "#26333c", "rangemode": "tozero"},
    )

    error_figure = make_subplots(specs=[[{"secondary_y": True}]])
    error_figure.add_trace(
        go.Scatter(
            x=[row["noise_sigma_px"] for row in experiment_results],
            y=[row["rotation_error_deg"] for row in experiment_results],
            mode="lines+markers",
            name="Rotation error",
            marker={"color": "#ff9d59", "size": 8},
            line={"color": "#ff9d59"},
            hovertemplate="Noise σ=%{x:.1f}px<br>Rotation=%{y:.4f}°<extra></extra>",
        ),
        secondary_y=False,
    )
    error_figure.add_trace(
        go.Scatter(
            x=[row["noise_sigma_px"] for row in experiment_results],
            y=[row["translation_error_m"] for row in experiment_results],
            mode="lines+markers",
            name="Translation error",
            marker={"color": "#7eace7", "size": 8},
            line={"color": "#7eace7"},
            hovertemplate="Noise σ=%{x:.1f}px<br>Translation=%{y:.5f}m<extra></extra>",
        ),
        secondary_y=True,
    )
    error_figure.update_layout(
        height=300,
        margin={"l": 12, "r": 12, "t": 12, "b": 12},
        paper_bgcolor="#121920",
        plot_bgcolor="#10151b",
        font={"color": "#dce8ee"},
        legend={"orientation": "h", "y": 1.12},
    )
    error_figure.update_xaxes(title_text="Image noise σ (px)", gridcolor="#26333c")
    error_figure.update_yaxes(
        title_text="Rotation error (degrees)", gridcolor="#26333c", secondary_y=False
    )
    error_figure.update_yaxes(
        title_text="Translation error (metres)", gridcolor="#26333c", secondary_y=True
    )

    rmse_column, error_column = st.columns(2, gap="medium")
    with rmse_column:
        st.markdown("### Reprojection RMSE vs. Noise Level")
        st.plotly_chart(
            rmse_figure, width="stretch", config={"displayModeBar": False}
        )
    with error_column:
        st.markdown("### Extrinsic Parameter Error vs. Noise Level")
        st.plotly_chart(
            error_figure, width="stretch", config={"displayModeBar": False}
        )

    def format_number(value: float, precision: int) -> str:
        return f"{value:.{precision}f}" if np.isfinite(value) else "—"

    result_table = []
    for row in experiment_results:
        recovered = np.asarray(row["parameters"])
        result_table.append(
            {
                "Noise (px)": f"{row['noise_sigma_px']:.1f}",
                "Final RMSE (px)": format_number(row["final_rmse_px"], 4),
                "Rotation error (deg)": format_number(row["rotation_error_deg"], 4),
                "Translation error (m)": format_number(row["translation_error_m"], 5),
                "Optimizer success": "Yes" if row["success"] else "No",
                "Time (s)": format_number(row["execution_time_s"], 3),
                "Roll (deg)": format_number(np.rad2deg(recovered[0]), 4),
                "Pitch (deg)": format_number(np.rad2deg(recovered[1]), 4),
                "Yaw (deg)": format_number(np.rad2deg(recovered[2]), 4),
                "tx (m)": format_number(recovered[3], 5),
                "ty (m)": format_number(recovered[4], 5),
                "tz (m)": format_number(recovered[5], 5),
            }
        )
    st.markdown("### Results table")
    st.table(result_table)
    failed_results = [row for row in experiment_results if not row["success"]]
    if failed_results:
        with st.expander("Optimization failure details"):
            for row in failed_results:
                st.write(
                    f"σ={row['noise_sigma_px']:.1f}px: "
                    f"{row['message'] or 'optimizer did not converge'}"
                )
else:
    st.caption(
        "No robustness run is stored yet. Run the experiment to generate the five-level "
        "comparison; changing calibration sliders does not launch it."
    )

st.markdown("## Monte Carlo Robustness Evaluation")
st.markdown(
    "Repeat calibration with independent image-noise realizations to estimate the "
    "average accuracy and trial-to-trial variability. The ground-truth scene and "
    "initial six-DoF perturbation stay fixed across all trials."
)
monte_carlo_controls = st.columns(2)
with monte_carlo_controls[0]:
    monte_carlo_trials = int(
        st.number_input(
            "Trials per noise level",
            min_value=1,
            max_value=100,
            value=MONTE_CARLO_TRIALS_DEFAULT,
            step=1,
            key="monte_carlo_trials_control",
        )
    )
with monte_carlo_controls[1]:
    monte_carlo_seed = int(
        st.number_input(
            "Master random seed",
            min_value=0,
            max_value=2**32 - 1,
            value=MONTE_CARLO_MASTER_SEED_DEFAULT,
            step=1,
            key="monte_carlo_seed_control",
        )
    )

monte_carlo_run_column, monte_carlo_reset_column = st.columns([1, 1])
run_monte_carlo_clicked = monte_carlo_run_column.button(
    "Run Monte Carlo Experiment",
    type="primary",
    key="run_monte_carlo_experiment",
)
reset_monte_carlo_clicked = monte_carlo_reset_column.button(
    "Reset Monte Carlo results",
    key="reset_monte_carlo_experiment",
)
if run_monte_carlo_clicked:
    total_runs = len(NOISE_LEVELS_PX) * monte_carlo_trials
    progress_bar = st.progress(0.0, text=f"Preparing {total_runs} calibration runs…")

    def update_monte_carlo_progress(completed: int, total: int) -> None:
        progress_bar.progress(
            completed / total,
            text=f"Calibration runs: {completed}/{total}",
        )

    with st.spinner("Running independent Monte Carlo trials…"):
        monte_carlo_result = run_monte_carlo_experiment(
            scene["lidar_correspondences"],
            scene["pixels"],
            num_trials=monte_carlo_trials,
            master_seed=monte_carlo_seed,
            initial_parameters=EXPERIMENT_INITIAL_PARAMETERS,
            progress_callback=update_monte_carlo_progress,
        )
    progress_bar.empty()
    monte_carlo_result["completed_at"] = datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )
    st.session_state.monte_carlo_experiment_result = monte_carlo_result
elif reset_monte_carlo_clicked:
    st.session_state.pop("monte_carlo_experiment_result", None)

monte_carlo_result = st.session_state.get("monte_carlo_experiment_result")
if monte_carlo_result:
    summaries = monte_carlo_result["summary"]
    trial_results = monte_carlo_result["trials"]
    attempted_runs = len(trial_results)
    successful_runs = sum(int(row["successful_runs"]) for row in summaries)
    st.info(
        f"Latest completed run: {monte_carlo_result['completed_at']} · "
        f"{monte_carlo_result['num_trials_per_level']} trials/noise level · "
        f"master seed {monte_carlo_result['master_seed']} · "
        f"{successful_runs}/{attempted_runs} successful."
    )
    st.caption(
        "Levels: "
        + ", ".join(f"{value:.1f}px" for value in monte_carlo_result["noise_levels_px"])
        + " · Initial perturbation: "
        + format_parameters(np.asarray(monte_carlo_result["initial_parameters"]))
    )
    if successful_runs < attempted_runs:
        st.warning(
            "Some optimizations failed. Failed runs are excluded from accuracy "
            "statistics and remain visible in the detailed trial results."
        )

    rmse_mc_figure = monte_carlo_metric_figure(
        summaries,
        "mean_rmse_px",
        "std_rmse_px",
        "Mean reprojection RMSE (px)",
        "#64cbd5",
    )
    rotation_mc_figure = monte_carlo_metric_figure(
        summaries,
        "mean_rotation_error_deg",
        "std_rotation_error_deg",
        "Mean rotation error (degrees)",
        "#ff9d59",
    )
    translation_mc_figure = monte_carlo_metric_figure(
        summaries,
        "mean_translation_error_m",
        "std_translation_error_m",
        "Mean translation error (metres)",
        "#7eace7",
    )
    mc_chart_columns = st.columns(3, gap="medium")
    with mc_chart_columns[0]:
        st.markdown("### Reprojection RMSE vs. Noise Level")
        st.plotly_chart(
            rmse_mc_figure, width="stretch", config={"displayModeBar": False}
        )
    with mc_chart_columns[1]:
        st.markdown("### Rotation Recovery Error vs. Noise Level")
        st.plotly_chart(
            rotation_mc_figure,
            width="stretch",
            config={"displayModeBar": False},
        )
    with mc_chart_columns[2]:
        st.markdown("### Translation Recovery Error vs. Noise Level")
        st.plotly_chart(
            translation_mc_figure,
            width="stretch",
            config={"displayModeBar": False},
        )

    def format_stat(value: float, precision: int) -> str:
        return f"{value:.{precision}f}" if np.isfinite(value) else "—"

    summary_table = []
    for row in summaries:
        summary_table.append(
            {
                "Noise level (px)": f"{row['noise_sigma_px']:.1f}",
                "Successful runs": f"{row['successful_runs']}/{row['trials']}",
                "Failed runs": row["failed_runs"],
                "Success rate": f"{100 * row['success_rate']:.1f}%",
                "Mean RMSE (px)": format_stat(row["mean_rmse_px"], 4),
                "RMSE std (px)": format_stat(row["std_rmse_px"], 4),
                "Mean rotation error (deg)": format_stat(
                    row["mean_rotation_error_deg"], 5
                ),
                "Rotation error std (deg)": format_stat(
                    row["std_rotation_error_deg"], 5
                ),
                "Mean translation error (m)": format_stat(
                    row["mean_translation_error_m"], 6
                ),
                "Translation error std (m)": format_stat(
                    row["std_translation_error_m"], 6
                ),
                "Mean time (s)": format_stat(row["mean_execution_time_s"], 3),
            }
        )
    st.markdown("### Monte Carlo summary")
    st.table(summary_table)

    with st.expander(f"Detailed trial results ({attempted_runs} runs)"):
        detailed_rows = []
        for row in trial_results:
            recovered = np.asarray(row["parameters"])
            detailed_rows.append(
                {
                    "Noise σ (px)": row["noise_sigma_px"],
                    "Trial": row["trial"],
                    "Noise seed": row["noise_seed"],
                    "Final RMSE (px)": row["final_rmse_px"],
                    "Rotation error (deg)": row["rotation_error_deg"],
                    "Translation error (m)": row["translation_error_m"],
                    "Success": row["success"],
                    "Time (s)": row["execution_time_s"],
                    "Roll (deg)": np.rad2deg(recovered[0]),
                    "Pitch (deg)": np.rad2deg(recovered[1]),
                    "Yaw (deg)": np.rad2deg(recovered[2]),
                    "tx (m)": recovered[3],
                    "ty (m)": recovered[4],
                    "tz (m)": recovered[5],
                }
            )
        st.dataframe(
            detailed_rows,
            width="stretch",
            hide_index=True,
            height=420,
        )
else:
    st.caption(
        "No Monte Carlo results are stored yet. Defaults are 30 trials per noise "
        "level and master seed 2026. Configuration changes do not run the experiment."
    )

with st.expander("Projection model and conventions"):
    st.markdown(
        """
        **Frames.** LiDAR uses X forward, Y left, and Z up. Camera uses X
        right, Y down, and Z forward. The nominal conversion maps
        `(X_L, Y_L, Z_L)` to `(-Y_L, -Z_L, X_L)`.

        **Composition.** The parameter vector is `[roll, pitch, yaw, tx, ty,
        tz]`. Its camera-frame perturbation is applied after the fixed nominal
        conversion. Angles use SciPy's lowercase `xyz` Euler convention;
        zero offsets reproduce the nominal conversion exactly.

        **Intrinsics and projection.** The image is 1280 × 720 pixels, with
        focal lengths of 800 pixels and principal point `(640, 360)`.
        **Objective.** Minimize the mean squared 2D residual over known
        LiDAR-to-pixel pairs. Live RMSE and optimization use the same un-clipped
        correspondence set; the optimizer applies a finite depth barrier to keep
        projections in front of the camera.
        """
    )
    st.latex(r"(X_C,Y_C,Z_C)=(-Y_L,-Z_L,X_L)")
    st.latex(
        r"T_{CL}=T_{\mathrm{perturb}}T_0,\qquad "
        r"K=\begin{bmatrix}800&0&640\\0&800&360\\0&0&1\end{bmatrix}"
    )
    st.latex(
        r"u=800\frac{X_C}{Z_C}+640,\qquad "
        r"v=800\frac{Y_C}{Z_C}+360"
    )
    st.caption(
        f"Image: {IMAGE_WIDTH} × {IMAGE_HEIGHT} px · "
        f"fx={CAMERA_MATRIX[0, 0]:.0f}, fy={CAMERA_MATRIX[1, 1]:.0f} px"
    )
