import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from .station_io import StationIO
else:
    from station_io import StationIO

class StationIOTest(unittest.TestCase):
    def test_no_hardware_by_default(self):
        connect = Mock()
        io = StationIO({}, connect)
        self.assertFalse(io.has_signal or io.has_lamp)
        self.assertFalse(io.read_person())
        self.assertFalse(io.set_lamp("red"))
        connect.assert_not_called()

    def test_camera_signal_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "person.txt"
            io = StationIO({"MODULEC_PERSON_SIGNAL": str(path)})
            self.assertTrue(io.read_person())
            self.assertTrue(io.signal_error)
            for value, blocked, failed in [(b"1\n", True, False), (b"0\n", False, False),
                                           (b"", True, True), (b"\xff", True, True),
                                           (b"0\n1", True, True)]:
                with self.subTest(value=value):
                    path.write_bytes(value)
                    self.assertEqual(io.read_person(), blocked)
                    self.assertEqual(bool(io.signal_error), failed)
            path.write_bytes(b"0")
            os.utime(path, (1, 1))
            self.assertTrue(io.read_person())
            self.assertTrue(io.signal_error)
            path.write_bytes(b"0")
            self.assertFalse(io.read_person())
            self.assertIsNone(io.signal_error)

    def test_lamp_changes_only_and_can_recover(self):
        driver = Mock()
        driver.setLamp.side_effect = [None, None, OSError("offline"), None, None]
        connect = Mock(return_value=driver)
        io = StationIO({"MODULEC_LAMP_HOST": "test-stub"}, connect)
        with patch("time.monotonic", return_value=10) as clock:
            self.assertTrue(io.set_lamp("blue"))
            self.assertTrue(io.set_lamp("blue"))
            self.assertTrue(io.set_lamp("green"))
            self.assertFalse(io.set_lamp("red"))
            self.assertEqual(io.lamp_error, "offline")
            self.assertFalse(io.set_lamp("red"))
            clock.return_value = 11
            self.assertTrue(io.set_lamp("red"))
            self.assertIsNone(io.lamp_error)
            self.assertTrue(io.set_lamp("yellow"))
        self.assertEqual([x.args[0] for x in driver.setLamp.call_args_list],
                         ["1000", "0100", "0001", "0001", "0010"])


if __name__ == "__main__":
    unittest.main()
