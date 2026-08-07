import asyncio
from types import SimpleNamespace

from mobilerun.agent.utils.actions import click
from mobilerun.tools.ui.state import UIState


def _state(elements):
    return UIState(
        elements=elements,
        formatted_text="",
        focused_text="",
        phone_state={},
        screen_width=1008,
        screen_height=2244,
    )


def test_clear_point_keeps_center_when_target_is_not_overlapped():
    state = _state(
        [
            {
                "index": 1,
                "className": "android.widget.FrameLayout",
                "bounds": "0,0,1008,2244",
            },
            {
                "index": 2,
                "className": "android.widget.Button",
                "text": "Continue",
                "bounds": "400,500,600,600",
            },
        ]
    )

    assert state.get_clear_point(2) == (500, 550)


def test_clear_point_avoids_telegram_send_bounds_overlapping_composer():
    state = _state(
        [
            {
                "index": 1,
                "className": "android.widget.FrameLayout",
                "bounds": "0,0,1008,2244",
            },
            {
                "index": 11,
                "className": "android.widget.EditText",
                "text": "Я тебя люблю",
                "bounds": "129,1908,888,2000",
            },
            {
                "index": 12,
                "className": "android.widget.ImageView",
                "text": "Прикрепить медиа",
                "bounds": "819,1926,868,1975",
            },
            {
                "index": 13,
                "className": "android.view.View",
                "text": "Отправить",
                "bounds": "767,1898,992,1997",
            },
        ]
    )

    x, y = state.get_clear_point(13)

    assert 888 <= x < 992
    assert 1898 <= y < 1997


def test_clear_point_ignores_target_children():
    state = _state(
        [
            {
                "index": 1,
                "className": "android.widget.Button",
                "text": "Continue",
                "bounds": "400,500,600,600",
                "children": [
                    {
                        "index": 2,
                        "className": "android.widget.TextView",
                        "text": "Continue",
                        "bounds": "430,520,570,580",
                    }
                ],
            }
        ]
    )

    assert state.get_clear_point(1) == (500, 550)


def test_click_uses_clear_point_for_driver_tap():
    class Driver:
        def __init__(self):
            self.taps = []

        async def tap(self, x, y):
            self.taps.append((x, y))

    state = _state(
        [
            {
                "index": 11,
                "className": "android.widget.EditText",
                "bounds": "129,1908,888,2000",
            },
            {
                "index": 13,
                "className": "android.view.View",
                "text": "Отправить",
                "bounds": "767,1898,992,1997",
            },
        ]
    )
    driver = Driver()
    ctx = SimpleNamespace(driver=driver, ui=state)

    result = asyncio.run(click(13, ctx=ctx))

    assert result.success
    assert driver.taps == [state.get_clear_point(13)]
    assert driver.taps[0][0] >= 888
