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


    def test_png_tokens_follow_its_size(self):
        import base64, struct
        from engines import image_tokens
        def png(width, height):
            head = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(head).decode()}}
        self.assertEqual(image_tokens([{"content": [png(1600, 1000)]}], 1024), 50 * 32 + 2)
        self.assertEqual(image_tokens([{"content": [png(4096, 4096)]}], 1024), 64 * 64 + 2)
        self.assertEqual(image_tokens([{"content": [{"type": "image_url", "image_url": {"url": "https://x/y.jpg"}}]}], 1024), 1024)

if __name__ == "__main__":
    unittest.main()
