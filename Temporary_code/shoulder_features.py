FEATURES = ("head_offset", "hip_rise", "shoulder_rise")


def shoulder_features(nose_y, shoulder_y, hip_y, ref):
    size = ref["torso_height"]

    return (
        (nose_y - ref["chest_y"]) / size,
        (ref["hip_y"] - hip_y) / size,
        (ref["shoulder_y"] - shoulder_y) / size,
    )