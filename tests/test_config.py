import tempfile
import unittest
from pathlib import Path

from app.config import find_tesseract


class FindTesseractTests(unittest.TestCase):
    def test_environment_setting_wins(self):
        self.assertEqual(find_tesseract("D:/x/tesseract.exe", which=lambda n: None, candidates=[]), "D:/x/tesseract.exe")

    def test_program_already_on_path_needs_no_setting(self):
        self.assertEqual(find_tesseract("", which=lambda n: "C:/somewhere/tesseract.exe", candidates=[]), "")

    def test_usual_install_folder_is_found_even_when_path_is_not_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "tesseract.exe"
            exe.write_text("x")
            self.assertEqual(find_tesseract("", which=lambda n: None, candidates=[Path(tmp) / "missing.exe", exe]), str(exe))

    def test_nothing_found_gives_empty(self):
        self.assertEqual(find_tesseract("", which=lambda n: None, candidates=[Path("Z:/nope/tesseract.exe")]), "")


if __name__ == "__main__":
    unittest.main()