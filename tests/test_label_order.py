"""Training labels must match the app: 0 = Normal, 1 = Cancerous."""

from PIL import Image

from src.data.augmentation import create_augmented_generator


def test_cancerous_is_the_positive_class(tmp_path):
    for name in ("Cancerous", "Normal"):
        (tmp_path / name).mkdir()
        Image.new("RGB", (8, 8)).save(tmp_path / name / "a.png")

    for is_training in (True, False):
        generator = create_augmented_generator(str(tmp_path), is_training=is_training)
        assert generator.class_indices == {"Normal": 0, "Cancerous": 1}
