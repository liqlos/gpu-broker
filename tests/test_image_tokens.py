import unittest

from app import count_image_parts


class ImageTokenTests(unittest.TestCase):
    def test_counts_every_image_part(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "user", "content": [{"type": "input_image", "image_url": "y"}, {"type": "image", "source": {}}]},
        ]
        self.assertEqual(count_image_parts(messages), 3)

    def test_text_only_and_malformed_input(self):
        self.assertEqual(count_image_parts([{"role": "user", "content": "hello"}]), 0)
        self.assertEqual(count_image_parts(None), 0)
        self.assertEqual(count_image_parts(["x", {"content": [None, 1]}]), 0)


if __name__ == "__main__":
    unittest.main()
