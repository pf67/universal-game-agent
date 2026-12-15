import sys
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.action_dsl import (  # noqa: E402
    format_click_action,
    format_drag_action,
    format_key_action,
    format_keys_action,
    format_note_action,
    format_wait_action,
    format_wheel_action,
    gba_buttons_to_dsl,
    normalize_point,
    validate_action_dsl,
    vk_to_canonical_key,
)


class ActionDSLTests(unittest.TestCase):
    def test_valid_actions_roundtrip(self) -> None:
        samples = [
            format_key_action("z"),
            format_key_action("right", hold_ms=320),
            format_keys_action(["W", "SHIFT"], duration_ms=260),
            format_click_action(500, 620, "left"),
            format_click_action(100, 200, "right"),
            format_click_action(50, 50, "middle"),
            format_drag_action(300, 880, 520, 400),
            format_wheel_action(-3),
            format_wait_action(400),
            format_note_action("Boss weak to fire"),
        ]
        expected = [
            "ACT key=Z",
            "ACT hold=RIGHT 300",
            "ACT keys=SHIFT,W 250",
            "ACT click=500,620",
            "ACT rclick=100,200",
            "ACT mclick=50,50",
            "ACT drag=300,880->520,400",
            "ACT wheel=-3",
            "ACT wait=400",
            'ACT note="Boss weak to fire"',
        ]
        self.assertEqual(samples, expected)
        for line in samples:
            parsed = validate_action_dsl(line)
            self.assertEqual(parsed.canonical, line)

    def test_invalid_actions_rejected(self) -> None:
        bad = [
            "",
            "click 10,20",
            "ACT click=1001,20",
            "ACT key=UNKNOWNKEY",
            "ACT keys=A,A 200",
            "ACT wheel=0",
            "ACT key=Z\nACT key=X",
            'ACT note=""',
        ]
        for b in bad:
            with self.assertRaises(ValueError, msg=f"Should reject {b!r}"):
                validate_action_dsl(b)

    def test_vk_and_gba_mappings(self) -> None:
        self.assertEqual(vk_to_canonical_key(87), "W")
        self.assertEqual(vk_to_canonical_key(13), "ENTER")
        self.assertEqual(vk_to_canonical_key(160), "SHIFT")
        self.assertEqual(vk_to_canonical_key(39), "RIGHT")
        self.assertEqual(gba_buttons_to_dsl(["a"]), "ACT key=Z")
        self.assertEqual(gba_buttons_to_dsl(["up", "b"], hold_ms=200), "ACT keys=UP,X 200")
        self.assertEqual(normalize_point(960, 540, 1920, 1080), (500, 500))


if __name__ == "__main__":
    unittest.main()
