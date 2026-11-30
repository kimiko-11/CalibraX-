"""Beginner-friendly learning UI for the CalibraX calibration simulator."""

from __future__ import annotations

import streamlit as st


_ERROR_EXAMPLES = (
    ("Roll", "roll", 1.0, "°", "Turn around the camera's right-pointing X axis."),
    ("Pitch", "pitch", 1.0, "°", "Turn around the camera's downward Y axis."),
    ("Yaw", "yaw", 1.0, "°", "Turn around the camera's forward-looking Z axis."),
    ("tx · right", "translation_x", 0.10, " m", "Move the points sideways in the image."),
    ("ty · down", "translation_y", 0.10, " m", "Move the points up or down in the image."),
    ("tz · forward", "translation_z", 0.10, " m", "Change apparent point size; nearby points are affected more."),
)


def _set_demo_parameter(key: str, value: float) -> None:
    """Set an existing sidebar control before Streamlit reruns the app."""
    st.session_state[key] = value


def render_learning_section() -> None:
    """Render a hands-on tutorial without changing calibration calculations."""
    with st.container(key="learning-section"):
        st.markdown("## Learn Calibration")
        st.caption(
            "Try a small change, watch where the dots move, then let CalibraX "
            "find the alignment again."
        )

        with st.container(border=True):
            st.markdown("### Start here · your first experiment")
            st.markdown(
                """
                **The idea:** LiDAR measures *where* things are in 3D. A camera
                shows *where they appear* in a flat picture. Calibration lines
                those two views up.

                1. Click **Try +1° yaw** below.
                2. Look at **Camera image plane** below this lesson. Orange ×
                   marks are the shifted LiDAR points; cyan/blue marks are
                   where the same points should be.
                3. Click **Auto-calibrate** in the left sidebar. Watch the
                   orange marks move toward the reference and the RMSE drop.
                4. Click **Reset** in the sidebar to try again.
                """
            )
            st.button(
                "Try +1° yaw",
                key="learning_quick_yaw",
                on_click=_set_demo_parameter,
                args=("yaw", 1.0),
            )
            st.caption(
                "The example changes the real sidebar control. You can also "
                "adjust any slider yourself; use Reset to clear the offsets."
            )

        basics_tab, try_tab, projection_tab, results_tab = st.tabs(
            [
                "What am I looking at?",
                "Try the six errors",
                "How does projection work?",
                "Calibrate & read results",
            ]
        )

        with basics_tab:
            st.markdown("### Two sensors, two views")
            left, right = st.columns(2, gap="medium")
            with left:
                st.markdown(
                    """
                    **LiDAR** sends laser light and measures how long it takes
                    to bounce back. The distances become 3D dots around the
                    vehicle.

                    **A camera** collects light into a flat image made of
                    pixels. A pixel tells us a direction in the picture, not
                    distance by itself.
                    """
                )
            with right:
                st.markdown(
                    """
                    Using both helps a vehicle connect an object's distance
                    with its appearance. But the sensors face different
                    directions and sit in different places. Their coordinate
                    axes do not automatically line up.

                    **Extrinsic calibration** is finding the rotation and
                    shift that make the LiDAR dots land in the right place in
                    the camera image.
                    """
                )
            st.info(
                "Think of a car seen by both sensors. LiDAR finds the car, but "
                "a wrong alignment draws its orange dots beside the car in the "
                "image. The sensors are fine—the estimated alignment needs "
                "correcting."
            )
            st.markdown("### The scene in this simulator")
            st.markdown(
                "CalibraX makes a flat ground and three box-shaped objects "
                "about **10 m, 25 m, and 50 m** away. It already knows where "
                "each 3D dot should land in its ideal camera image. These "
                "known pairs let you try calibration without taking photos "
                "or marking points by hand."
            )
            with st.expander("Camera settings vs. sensor alignment"):
                st.markdown(
                    """
                    **Camera intrinsics** are its built-in image settings:
                    focal length and the image centre. **Extrinsics** are the
                    rotation and position that align the camera with LiDAR.
                    This app keeps the camera settings fixed and changes only
                    the six alignment offsets.
                    """
                )

        with try_tab:
            st.markdown("### Change one thing and watch")
            st.markdown(
                "Each button below sets one small offset in the existing "
                "sidebar. Then look at the camera plot: orange × marks are "
                "the current projection; cyan/blue marks are the reference. "
                "Try one button at a time, then use **Reset** before the next."
            )
            st.caption(
                "The three angles are turns around camera axes. The three "
                "shifts are in camera directions: right, down, and forward."
            )
            columns = st.columns(3, gap="medium")
            for index, (label, key, amount, unit, effect) in enumerate(_ERROR_EXAMPLES):
                with columns[index % 3]:
                    with st.container(border=True):
                        st.markdown(f"**{label}**")
                        st.caption(effect)
                        st.button(
                            f"Try +{amount:g}{unit}",
                            key=f"learning_try_{key}",
                            on_click=_set_demo_parameter,
                            args=(key, amount),
                            width="stretch",
                        )
            with st.expander("Why can a tiny change move dots noticeably?"):
                st.markdown(
                    """
                    The camera turns directions into pixels. A small turn can
                    move points across many pixels. A sideways shift of 10 cm
                    is about 8 pixels at 10 m, but only about 1.6 pixels at
                    50 m with this camera. That is why the near and far boxes
                    are useful to compare.

                    The exact movement depends on which axis you change and
                    where the point is. Try the buttons and watch the plot
                    rather than memorizing a rule.
                    """
                )

        with projection_tab:
            st.markdown("### Follow one dot from LiDAR to camera")
            st.markdown(
                """
                **1. LiDAR finds a 3D dot** — for example, a point on one of
                the boxes.

                **2. CalibraX converts its coordinates** from the LiDAR axes
                to the camera axes, then applies the six offsets.

                **3. The camera model turns the 3D position into a pixel** —
                the spot where that dot should appear in the image.

                **4. CalibraX compares spots.** The gap between the orange
                prediction and its reference is the reprojection error.
                """
            )
            st.info(
                "In this app the LiDAR points +X forward, +Y left, +Z up. "
                "Camera points +X right, +Y down, +Z forward. The sliders "
                "describe turns and shifts in the **camera** directions."
            )
            with st.expander("Optional: the math behind those steps"):
                st.markdown(
                    "The app first converts LiDAR axes to camera axes, then "
                    "applies a camera-frame rotation and shift. The rotation "
                    "uses SciPy's lowercase `xyz` Euler convention."
                )
                st.latex(
                    r"(X_C,Y_C,Z_C)=(-Y_L,-Z_L,X_L),\qquad "
                    r"T_{CL}=T_{\mathrm{perturb}}T_0"
                )
                st.markdown(
                    "For camera coordinates `(X_C, Y_C, Z_C)`, the focal "
                    "length sets the image scale and the principal point is "
                    "the image centre `(640, 360)`."
                )
                st.latex(
                    r"u=800\frac{X_C}{Z_C}+640,\qquad "
                    r"v=800\frac{Y_C}{Z_C}+360"
                )
                st.markdown(
                    "`u` and `v` are pixel positions. `Z_C` is distance "
                    "forward from the camera. The division by depth is why "
                    "nearby points move more from a translation."
                )

        with results_tab:
            st.markdown("### Let Auto-calibrate undo the change")
            st.markdown(
                """
                **Auto-calibrate** searches for values of all six offsets
                that bring the orange dots close to their known reference
                spots. Those saved 3D-to-pixel pairs are called
                **correspondences**—a match between a LiDAR dot and its
                correct image pixel. CalibraX creates them automatically for
                this synthetic scene.
                """
            )
            st.markdown("### Read the result")
            st.markdown(
                """
                - **Initial RMSE** is the average starting mismatch, in pixels.
                - **Final RMSE** is the mismatch after fitting. Smaller means
                  the dots are closer to their reference spots.
                - **Recovered parameters** show the six offsets the optimizer
                  chose. With a +1° yaw test, look for yaw moving back toward
                  zero.
                """
            )
            st.warning(
                "A low error here means the optimizer matched this clean "
                "synthetic scene. Real cameras and LiDAR have noise, missed "
                "matches, lens effects, and timing differences, so a good "
                "simulator result does not prove real sensors are calibrated."
            )
            with st.expander("Optional: what does RMSE calculate?"):
                st.markdown(
                    "For every matched dot, measure its horizontal and "
                    "vertical pixel gap. RMSE combines those gaps into one "
                    "typical error value in pixels:"
                )
                st.latex(
                    r"\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}"
                    r"\left[(u_i-u_i^*)^2+(v_i-v_i^*)^2\right]}"
                    r"\;\text{pixels}"
                )
