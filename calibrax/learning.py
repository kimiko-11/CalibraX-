"""Educational UI for the CalibraX synthetic calibration application."""

from __future__ import annotations

import streamlit as st


_WALKTHROUGH = {
    "1 · Generate a synthetic environment": (
        "CalibraX creates a sampled ground plane and three cuboid obstacles "
        "centred 10 m, 25 m, and 50 m ahead. The scene and its ideal camera "
        "pixels are generated deterministically, so every experiment starts "
        "from the same known geometry.",
        "Look at the Synthetic LiDAR scene and Camera image plane above. The "
        "three obstacle ranges make it easier to compare near and far points.",
    ),
    "2 · Introduce calibration errors": (
        "Use the sidebar sliders to add roll, pitch, yaw, or camera-frame "
        "translation offsets. They simulate a sensor setup whose estimated "
        "alignment differs from the nominal LiDAR-to-camera alignment.",
        "Start with one small change at a time (for example, yaw +1° or "
        "X · right +0.10 m) so its effect is easy to isolate.",
    ),
    "3 · Observe the misalignment": (
        "The orange crosses show the current calibration; cyan/blue points "
        "are the clean synthetic reference. Their separation is the "
        "reprojection residual. The displacement plot shows how that "
        "separation varies with point range.",
        "A small rotation often shifts points across the image at all ranges. "
        "A translation usually moves nearby points more in pixels than "
        "distant points. The combined effect also depends on scene geometry.",
    ),
    "4 · Understand synthetic correspondences": (
        "A correspondence pairs a known LiDAR 3D point with the pixel where "
        "that same synthetic point should appear. CalibraX creates these "
        "pairs directly from its known scene and nominal transform; users do "
        "not need to annotate real images.",
        "The optimizer compares each transformed 3D point's predicted pixel "
        "with its paired reference pixel.",
    ),
    "5 · Run Auto-calibrate": (
        "Click Auto-calibrate in the sidebar. The bounded optimizer adjusts "
        "roll, pitch, yaw, and tx/ty/tz together to reduce mean squared "
        "pixel residual over the known correspondences.",
        "The fitted values are offsets applied to the fixed nominal "
        "coordinate conversion, not a replacement for that conversion.",
    ),
    "6 · Evaluate the results": (
        "Compare Initial RMSE with Final RMSE and inspect the recovered "
        "parameters. A lower final RMSE means the predicted points lie "
        "closer to their synthetic reference pixels.",
        "Use Reset to start again. A near-zero synthetic error demonstrates "
        "recovery for this idealized scene; it is not evidence of equivalent "
        "accuracy on real sensors.",
    ),
}


def render_learning_section() -> None:
    """Render the tutorial in its own visual container."""
    with st.container(key="learning-section"):
        _render_learning_content()


def _render_learning_content() -> None:
    """Render tutorial content without changing calibration state or calculations."""
    st.markdown("## Learn Calibration")
    st.caption(
        "A guided introduction to LiDAR-camera alignment, the projection model, "
        "and the controls in this simulator."
    )

    with st.container(border=True):
        st.markdown("### Quick Start")
        quick_start = st.columns(4)
        quick_start[0].markdown("**1 · Look**  \nCompare the synthetic scene with its camera projection.")
        quick_start[1].markdown("**2 · Perturb**  \nChange one sidebar angle or translation slider.")
        quick_start[2].markdown("**3 · Calibrate**  \nClick **Auto-calibrate** and watch the RMSE.")
        quick_start[3].markdown("**4 · Compare**  \nReview initial/final errors, then click **Reset**.")

    foundations_tab, errors_tab, projection_tab, workflow_tab, results_tab = st.tabs(
        [
            "1 · Fundamentals",
            "2 · Six errors",
            "3 · 3D → 2D projection",
            "4 · App walkthrough",
            "5 · Results",
        ]
    )

    with foundations_tab:
        st.markdown("### What is LiDAR-camera extrinsic calibration?")
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown(
                r"""
                **LiDAR** sends out laser pulses and measures how long their
                reflections take to return. Those distances, combined with
                beam directions, form a set of 3D points.

                **A camera** records light on a 2D image sensor. Each image
                location is a pixel; by itself, a pixel does not say how far
                away the visible object is.
                """
            )
        with right:
            st.markdown(
                r"""
                A robot or vehicle can use LiDAR depth and camera appearance
                together—for example, to associate a measured obstacle with
                the object seen in an image. The sensors have different
                physical origins and axis directions, so their coordinates
                are not directly interchangeable.

                **Extrinsic calibration** finds the rotation and translation
                that relate the LiDAR frame to the camera frame.
                """
            )
        st.info(
            "Imagine LiDAR detecting a car correctly, but the estimated sensor "
            "alignment is wrong. When its 3D returns are projected into the "
            "camera image, they land beside the car instead of on it. The car "
            "and the LiDAR measurements have not moved—the transform is wrong."
        )
        with st.expander("Intrinsic vs. extrinsic calibration"):
            st.markdown(
                """
                **Intrinsics** describe how a camera maps camera-frame rays to
                pixels: focal lengths, principal point, and (in fuller models)
                lens distortion. **Extrinsics** describe where one sensor
                frame is relative to another: a rotation and translation.

                CalibraX keeps its pinhole camera intrinsics fixed and
                estimates the six extrinsic offsets. Its synthetic projection
                does not model lens distortion.
                """
            )
        with st.expander("The coordinate frames used by this app"):
            st.markdown(
                """
                | Frame | +X | +Y | +Z |
                |---|---|---|---|
                | LiDAR | forward | left | up |
                | Camera | right | down | forward |

                The nominal conversion maps LiDAR coordinates to camera
                coordinates. Its matrix columns show where the LiDAR X, Y,
                and Z axes point in the camera frame.
                """
            )
            st.latex(
                r"(X_C,Y_C,Z_C)=(-Y_L,-Z_L,X_L),\qquad "
                r"R_0=\begin{bmatrix}0&-1&0\\0&0&-1\\1&0&0\end{bmatrix}"
            )
            st.markdown(
                "The six offsets are applied in camera coordinates: first the "
                "nominal conversion, then the perturbation. Translation is "
                "therefore right, down, and forward—not LiDAR X/Y/Z."
            )
            st.latex(r"T_{CL}=T_{\mathrm{perturb}}T_0")
            st.code(
                "LiDAR point  →  nominal axis conversion  →  camera-frame "
                "perturbation  →  camera projection  →  pixel",
                language=None,
            )

    with errors_tab:
        st.markdown("### Six calibration errors")
        st.markdown(
            "The sidebar exposes three rotation offsets (degrees) and three "
            "translation offsets (metres). For this app, rotation is the "
            "camera-frame lowercase `xyz` Euler sequence used by SciPy; the "
            "three angles compose in that sequence."
        )
        rotation_column, translation_column = st.columns(2, gap="medium")
        with rotation_column:
            st.markdown("#### Rotations · camera axes")
            st.markdown(
                """
                - **Roll (X):** turn about camera +X (right), like twisting
                  around a horizontal rod pointing to the right.
                - **Pitch (Y):** turn about camera +Y (down), like tipping
                  around a rod pointing down the image.
                - **Yaw (Z):** turn about camera +Z (forward), like spinning
                  around the viewing direction.
                """
            )
        with translation_column:
            st.markdown("#### Translations · camera axes")
            st.markdown(
                """
                - **tx (X · right):** slide the estimated camera-frame
                  alignment sideways.
                - **ty (Y · down):** slide it toward the bottom of the image.
                - **tz (Z · forward):** move it along the viewing direction.
                """
            )
        with st.expander("Why can a small error be visible?"):
                st.markdown(
                    """
                    Near the image centre, a small rotation of 1° (about 0.0175
                    radians) can shift a point by roughly 14 pixels with this
                    camera. A sideways translation has a depth-dependent effect:
                    a 10 cm offset is about 8 pixels at 10 m, but only 1.6 pixels
                    at 50 m. These are small-angle,
                near-centre examples, not exact predictions for every point.

                The live displacement-versus-range plot makes this contrast
                observable. Rotation and translation together can reinforce
                or partially cancel one another.
                """
            )
                st.latex(r"\text{rotation shift}\approx f\theta=800(0.0175)\approx14\text{ px}")
                st.latex(r"\text{translation shift}\approx\frac{f\,t}{Z}")
        st.caption(
            "Axes and rotation composition above follow the implementation: "
            "camera-frame perturbation × nominal LiDAR-to-camera conversion."
        )

    with projection_tab:
        st.markdown("### From a LiDAR point to an image pixel")
        st.markdown(
            """
            1. **Measure:** LiDAR returns a 3D point `p_L` in its own frame.
            2. **Transform:** rotate and translate it into camera coordinates.
            3. **Project:** use camera intrinsics to convert the camera-frame
               direction into image coordinates.
            4. **Compare:** measure the pixel difference from the known
               corresponding image point.
            """
        )
        with st.expander("Coordinate frames and extrinsic transform", expanded=True):
            st.markdown(
                """
                A **coordinate frame** is the origin and axis basis used to
                express a point. CalibraX transforms a LiDAR point using
                homogeneous coordinates: it applies the nominal axis
                conversion first, followed by the estimated camera-frame
                perturbation.
                """
            )
            st.latex(
                r"\tilde p_C=T_{CL}\tilde p_L,\qquad "
                r"T_{CL}=T_{\mathrm{perturb}}T_0,\qquad "
                r"T_{\mathrm{perturb}}=\begin{bmatrix}R_{\mathrm{perturb}}&t_C\\0&1\end{bmatrix}"
            )
            st.markdown(
                "Here `T_0` is the fixed nominal conversion; "
                "`R_perturb` comes from the camera-frame lowercase `xyz` "
                "Euler angles (roll, pitch, yaw); and `t_C = (tx, ty, tz)` "
                "is translation in metres along camera right/down/forward. "
                "The UI shows angles in degrees and the calculation uses radians."
            )
        with st.expander("Intrinsics, focal length, and principal point"):
            st.markdown(
                """
                The **intrinsic matrix** `K` contains the camera projection
                parameters. CalibraX uses an image size of 1280 × 720 pixels,
                focal lengths of 800 pixels, and a principal point at
                (640, 360).
                """
            )
            st.latex(
                r"K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}"
            )
            st.latex(
                r"u=f_x\frac{X_C}{Z_C}+c_x,\qquad "
                r"v=f_y\frac{Y_C}{Z_C}+c_y"
            )
            st.markdown(
                "Here `X_C`, `Y_C`, and `Z_C` are camera-frame coordinates; "
                "`Z_C` is forward depth; `u` and `v` are pixel coordinates; "
                "`f_x` and `f_y` are focal lengths in pixels; and "
                "`(c_x, c_y)` is the principal point."
            )
        with st.expander("What is reprojection error?"):
            st.markdown(
                """
                For `N` known 3D-to-2D matches, `(u_i, v_i)` is the predicted
                pixel and `(u_i*, v_i*)` is its reference pixel. CalibraX
                reports the root mean square 2D residual in pixels:
                """
            )
            st.latex(
                r"\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}"
                r"\left[(u_i-u_i^*)^2+(v_i-v_i^*)^2\right]}\;\text{pixels}"
            )
            st.markdown(
                "This summarizes how far projected points are from their "
                "paired pixels. The optimizer minimizes the corresponding "
                "mean squared residual and keeps points in front of the camera."
            )

    with workflow_tab:
        st.markdown("### Interactive walkthrough")
        st.caption(
            "Choose a step to see what the app is doing and what to try in its "
            "sidebar, plots, and result panel."
        )
        selected_step = st.selectbox(
            "Walkthrough step",
            list(_WALKTHROUGH),
            key="learning_walkthrough_step",
        )
        explanation, observation = _WALKTHROUGH[selected_step]
        st.markdown(f"**{explanation}**")
        st.info(observation)
        st.markdown(
            """
            **Synthetic correspondences** are pairs of generated LiDAR points
            and their ideal reference pixels. Because this app knows both the
            generated scene and nominal transform, it can create the pairs
            automatically instead of asking you to annotate real-world
            images. Auto-calibrate estimates all six offsets against those
            pairs.
            """
        )

    with results_tab:
        st.markdown("### Read the calibration results")
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown(
                """
                **RMSE** is a typical 2D pixel residual over the matched
                points. A lower value means the projected points, on average,
                are closer to their target pixels. Compare **Initial RMSE**
                (the slider settings before fitting) with **Final RMSE**
                (after fitting), and compare all six starting offsets with
                the recovered parameters.
                """
            )
        with right:
            st.markdown(
                """
                A low error is not automatically perfect real-world
                calibration. This scene has exact synthetic correspondences
                and fixed pinhole intrinsics; real systems also face noisy
                measurements, missed or ambiguous matches, occlusion,
                distortion, timing differences, and model mismatch.
                """
            )
        st.warning(
            "Treat CalibraX as a way to understand projection and optimization. "
            "Its synthetic recovery results are not validation on real LiDAR "
            "and camera data."
        )
