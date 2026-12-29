import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtTest import QTest

from desktop_app.settings_window import SettingsWindow, FIELD_METADATA


@pytest.fixture
def settings(qapp, tmp_path, monkeypatch):
    import desktop_app.settings_window as sw

    monkeypatch.setattr(sw, "get_config_path", lambda: tmp_path / "config.json")
    window = SettingsWindow()
    window.show()
    qapp.processEvents()
    yield window
    window.close()


def _visible_checkboxes(window):
    return [
        (key, widget)
        for key, widget in window._widgets.items()
        if isinstance(widget, type(window._widgets.get("tune_enabled")))
    ]


def test_checkbox_mouse_click_toggles_all_pages(settings, qapp):
    for category, label in __import__("desktop_app.settings_window", fromlist=["CATEGORIES"]).CATEGORIES:
        # Find checkbox fields on this category.
        pass
    for fm in FIELD_METADATA:
        if fm.field_type != "bool":
            continue
        widget = settings._widgets.get(fm.key)
        if widget is None:
            continue
        # Make the page visible by locating it in the stacked pages.
        page = widget.parentWidget()
        while page is not None and page not in [settings._pages.widget(i) for i in range(settings._pages.count())]:
            page = page.parentWidget()
        if page is None:
            continue
        settings._pages.setCurrentWidget(page)
        qapp.processEvents()
        start = widget.isChecked()
        click_pos = QPoint(20, widget.height() // 2)
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=click_pos)
        qapp.processEvents()
        assert widget.isChecked() is (not start), fm.key
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=click_pos)
        qapp.processEvents()
        assert widget.isChecked() is start, fm.key


def test_new_startup_checkboxes_click(settings, qapp):
    # Startup page is next to the appearance page.
    for i in range(settings._sidebar.count()):
        if "Startup" in settings._sidebar.item(i).text():
            settings._sidebar.setCurrentRow(i)
            break
    qapp.processEvents()
    cb = settings._widgets["autostart_on_login"]
    assert cb.isChecked() is False
    QTest.mouseClick(cb, Qt.MouseButton.LeftButton, pos=QPoint(20, cb.height() // 2))
    qapp.processEvents()
    assert cb.isChecked() is True
