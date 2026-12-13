# Three measurements used by TensorFlow to recognise the player's posture
FEATURES = ("head_offset", "hip_rise", "shoulder_rise")


def shoulder_features(nose_y, shoulder_y, hip_y, ref):

    # Use the player's torso height as a reference so the calculations
    # can work for players of different sizes and distances from the camera
    size = ref["torso_height"]

    return (
        # Check how far the nose is above or below the original chest position
        (nose_y - ref["chest_y"]) / size,

        # Check how far the hips have risen from the standing position
        (ref["hip_y"] - hip_y) / size,

        # Check how far the shoulders have risen from the standing position
        (ref["shoulder_y"] - shoulder_y) / size,
    )