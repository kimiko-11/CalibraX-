"""A gentle introduction to LiDAR, camera pixels, and sensor alignment."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
FX = FY = 800.0
CX = IMAGE_WIDTH / 2.0
CY = IMAGE_HEIGHT / 2.0


st.set_page_config(
    page_title="Learn the Basics | CalibraX",
    page_icon="📖",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #10151b; color: #e7eef5; }
    [data-testid="stSidebar"] { background: #151d25; border-right: 1px solid #263541; }
    [data-testid="stHeader"] { background: rgba(16, 21, 27, 0.92); }
    h1, h2, h3 { color: #edf5fb; letter-spacing: -0.025em; }
    .basics-hero { border: 1px solid #31515e;
        background: linear-gradient(120deg, #19323d, #17232c);
        border-radius: 14px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem; }
    .basics-kicker { color: #75d9e3; font-size: .75rem; font-weight: 700;
        letter-spacing: .14em; }
    .basics-note { color: #a9bac5; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="basics-hero">
      <div class="basics-kicker">CALIBRAX · A BEGINNER'S FIELD GUIDE</div>
      <h1 style="margin:.4rem 0">From a laser pulse to a pixel</h1>
      <p class="basics-note" style="margin-bottom:0">
        A short story about how two sensors describe the same world—and how
        we help their views meet.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("## Meet the two observers")
lidar_column, camera_column = st.columns(2, gap="medium")
with lidar_column:
    with st.container(border=True):
        st.markdown("### 🔦 LiDAR: “How far away?”")
        st.markdown(
            """
            Imagine a robot sending out a tiny flash of laser light. The light
            bounces off a box and comes back. By timing the round trip, LiDAR
            estimates the distance. It also knows the direction it sent the
            light, so it can place a **3D dot** where the box was.
            """
        )
        st.latex(r"\text{distance}\approx\frac{\text{speed of light}\times\text{return time}}{2}")
        st.caption(
            "The divide-by-two is because the light travels to the object and back."
        )
with camera_column:
    with st.container(border=True):
        st.markdown("### 📷 Camera: “Where in the picture?”")
        st.markdown(
            """
            A camera gathers light onto a flat sensor. That sensor is a grid
            of tiny squares called **pixels**. A pixel tells us where light
            landed in the picture; it does not tell us how far away the object
            is.

            Together, LiDAR can provide distance while the camera provides
            the picture. The robot can then connect “a box is 10 metres away”
            with “the box is over here in the image.”
            """
        )

st.markdown("## The catch: each sensor has its own map")
st.markdown(
    """
    Picture two people describing the same room: one says “three steps
    forward,” the other says “two steps to my left.” Those directions only
    make sense if we know where each person is standing and which way they
    face.

    Sensors work the same way. Each has a **coordinate frame**—a local map
    with an origin and three directions. CalibraX uses these directions:
    """
)
frame_left, frame_right = st.columns(2, gap="medium")
with frame_left:
    with st.container(border=True):
        st.markdown("**LiDAR's map**")
        st.markdown(
            """
            - **+X:** forward
            - **+Y:** left
            - **+Z:** up
            """
        )
with frame_right:
    with st.container(border=True):
        st.markdown("**Camera's map**")
        st.markdown(
            """
            - **+X:** right
            - **+Y:** down
            - **+Z:** forward, into the view
            """
        )
st.info(
    "A point can have different numbers in each map and still describe the "
    "same place. We need to convert the numbers from one sensor's map into "
    "the other's."
)

with st.expander("Optional: how CalibraX converts the maps"):
    st.markdown(
        "The simulator starts with a fixed axis conversion. Then it applies "
        "the six adjustable offsets in **camera directions**: three turns "
        "and three shifts. A zero offset means “use the fixed conversion as-is.”"
    )
    st.latex(
        r"(X_C,Y_C,Z_C)=(-Y_L,-Z_L,X_L),\qquad "
        r"T_{CL}=T_{\mathrm{perturb}}T_0"
    )
    st.caption(
        "The order matters: the app applies the adjustable camera-frame "
        "perturbation after the nominal LiDAR-to-camera conversion."
    )

st.markdown("## How does a 3D place become a 2D pixel?")
st.markdown(
    """
    Imagine a tiny pinhole camera. A light ray from the object passes through
    the pinhole and reaches the flat image. A nearby object appears farther
    from the image centre than a distant object in the same direction.

    The camera uses two fixed settings: **focal length** controls the image
    scale, and the **principal point** is the image centre. CalibraX's image
    is 1280 × 720 pixels, with an 800-pixel focal length and centre at (640, 360).
    """
)
with st.expander("Optional: the simple projection equation"):
    st.markdown(
        "For a point already expressed in the camera's map, divide its "
        "sideways and vertical positions by its forward distance. Scale by "
        "the focal length, then shift from the image centre:"
    )
    st.latex(
        r"u=f_x\frac{X_C}{Z_C}+c_x,\qquad "
        r"v=f_y\frac{Y_C}{Z_C}+c_y"
    )
    st.markdown(
        "`X_C` is right/left, `Y_C` is up/down, and `Z_C` is forward distance. "
        "`u` is the horizontal pixel and `v` the vertical pixel. "
        "`f_x, f_y` are focal lengths; `c_x, c_y` mark the image centre."
    )

st.markdown("### Try it: move a point and watch its pixel")
st.markdown(
    "This little explorer starts **after** the coordinate conversion. Move "
    "the point sideways, up/down, or farther away. Notice how the pixel "
    "changes. The camera settings stay fixed."
)
position_column, depth_column, preview_column = st.columns(
    [0.85, 0.85, 1.3], gap="medium"
)
with position_column:
    point_x = st.slider(
        "Point X · right (+) / left (−) · metres",
        min_value=-3.0,
        max_value=3.0,
        value=1.5,
        step=0.1,
        key="basics_point_x",
    )
with depth_column:
    point_y = st.slider(
        "Point Y · down (+) / up (−) · metres",
        min_value=-2.0,
        max_value=2.0,
        value=0.8,
        step=0.1,
        key="basics_point_y",
    )
    point_z = st.slider(
        "Point Z · forward distance · metres",
        min_value=5.0,
        max_value=50.0,
        value=10.0,
        step=1.0,
        key="basics_point_z",
    )

pixel_u = FX * point_x / point_z + CX
pixel_v = FY * point_y / point_z + CY
with preview_column:
    projection_figure = go.Figure()
    projection_figure.add_trace(
        go.Scatter(
            x=[CX, pixel_u],
            y=[CY, pixel_v],
            mode="lines+markers",
            line={"color": "#ff9d59", "width": 2, "dash": "dot"},
            marker={
                "color": ["#56d3e2", "#ff9d59"],
                "size": [11, 14],
                "symbol": ["circle", "x"],
            },
            hovertemplate="Pixel (%{x:.0f}, %{y:.0f})<extra></extra>",
            showlegend=False,
        )
    )
    projection_figure.update_layout(
        height=300,
        margin={"l": 12, "r": 12, "t": 12, "b": 12},
        paper_bgcolor="#19232b",
        plot_bgcolor="#10151b",
        font={"color": "#dce8ee"},
        xaxis={
            "title": "Image pixel · u",
            "range": [0, IMAGE_WIDTH],
            "gridcolor": "#293741",
        },
        yaxis={
            "title": "Image pixel · v",
            "range": [IMAGE_HEIGHT, 0],
            "gridcolor": "#293741",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        annotations=[
            {
                "x": CX,
                "y": CY,
                "text": "image centre",
                "showarrow": False,
                "yshift": 17,
                "font": {"color": "#56d3e2", "size": 11},
            },
            {
                "x": pixel_u,
                "y": pixel_v,
                "text": "your point",
                "showarrow": False,
                "yshift": -18,
                "font": {"color": "#ffad73", "size": 11},
            },
        ],
    )
    st.plotly_chart(
        projection_figure,
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption("Image coordinates start at the top-left: u goes right, v goes down.")

pixel_metric_column, meaning_column = st.columns([1, 2], gap="medium")
with pixel_metric_column:
    st.metric("Point lands near", f"({pixel_u:.0f}, {pixel_v:.0f}) px")
with meaning_column:
    st.info(
        f"At {point_z:.0f} m away, this point appears at about "
        f"**{pixel_u:.0f} px from the left** and **{pixel_v:.0f} px from the top**. "
        "Move it farther away and it moves closer to the image centre."
    )

st.markdown("## So what is calibration?")
st.markdown(
    """
    Calibration is the careful act of lining up the two maps. If the alignment
    is wrong, LiDAR may detect a car correctly while its dots are drawn beside
    the car in the camera image. The object did not move—the conversion between
    sensor maps is off.

    CalibraX lets you introduce six small mistakes, then asks an optimizer to
    undo them:
    """
)
error_columns = st.columns(3, gap="small")
for column, title, description in zip(
    error_columns,
    ("Three turns", "Three shifts", "One alignment"),
    (
        "**Roll, pitch, yaw** turn the camera-frame axes around X, Y, and Z.",
        "**tx, ty, tz** shift along camera right, down, and forward.",
        "The optimizer adjusts all six to bring projected dots back to their reference pixels.",
    ),
):
    with column:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(description)

st.markdown("### Ready to try the full simulator?")
st.markdown(
    """
    You now know the three ideas the simulator uses:

    1. LiDAR gives a 3D point in its own map.
    2. A transform converts it to the camera's map.
    3. The camera model turns it into a pixel.

    In the simulator, change one slider, compare the orange marks with the
    reference marks, then press **Auto-calibrate** and see whether the error
    gets smaller.
    """
)
st.page_link(
    Path(__file__).resolve().parent.parent / "app.py",
    label="Open the calibration simulator",
    icon=":material/tune:",
    use_container_width=True,
)
