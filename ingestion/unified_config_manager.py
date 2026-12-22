#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Config Manager
=======================
GUI for managing all pipeline JSON config (PySide6 / Qt — C++ core),
with controls to start/stop the fetch daemon and view real-time logs.

Design principles:
- High performance: Qt Model/View updates individual cells and does NOT rebuild the whole tree
    for each operation; search uses QSortFilterProxyModel (real-time filtering without rebuilding
    the model). JSON is read with orjson (Rust core) and written ATOMICALLY (temporary file + os.replace).
- Preserve 100% of the existing business logic and JSON structure — load→save round-trips do not
    change or lose data. Preserve indent=4 and ensure_ascii=False.

Manages five files (all in the same config/ directory):
  exchange_configs.json · historical_data_config.json · symbols_config.json
  all_timeframes.json · continuous_fetch_mode.json
"""

import os
import re
import sys
import json
import copy
import signal
import tempfile
from pathlib import Path

import orjson

from PySide6.QtCore import (Qt, QSortFilterProxyModel, QSettings, Signal,
                            QProcess, QProcessEnvironment)
from PySide6.QtGui import (QStandardItemModel, QStandardItem, QPalette, QColor,
                           QAction, QFont)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QGridLayout, QLabel, QPushButton, QLineEdit, QCheckBox,
    QSpinBox, QDoubleSpinBox, QComboBox, QTreeView, QTableView, QHeaderView,
    QAbstractItemView, QScrollArea, QGroupBox, QPlainTextEdit, QSplitter,
    QDialog, QDialogButtonBox, QMessageBox, QInputDialog, QFileDialog,
    QStatusBar, QStyleFactory, QStyledItemDelegate,
)

# ============================ Constants ============================
ROLE_META = Qt.UserRole + 1          # Attach metadata (node dict / path) to the item.
TF_KEY_RE = re.compile(r'^\d+[mhdwM]$')
DEFAULT_SETTLE_SECONDS = 5           # Matches exchange_utils._DEFAULT_SETTLE_SECONDS (exchange without its own value).

CONFIG_FILES = {
    'exchange':   'exchange_configs.json',
    'historical': 'historical_data_config.json',
    'symbols':    'symbols_config.json',
    'timeframes': 'all_timeframes.json',
    'continuous': 'continuous_fetch_mode.json',
}

GREEN = QColor('#1f6f43')
RED = QColor('#7a2230')
GREEN_FG = QColor('#7ee2a8')
RED_FG = QColor('#f1a7b0')


# ====================== Helper logic (ported unchanged) ======================
def parse_timeframe_key(key: str):
    """Parse a key such as '1h'/'30m'/'1d'/'1w'/'1M' into total minutes. Return None if invalid."""
    m = re.match(r'^(\d+)([mhdwM])', key)
    if not m:
        return None
    value, unit = int(m.group(1)), m.group(2)
    if unit == 'm':
        return value
    if unit == 'h':
        return value * 60
    if unit == 'd':
        return value * 24 * 60
    if unit == 'w':
        return value * 7 * 24 * 60
    if unit == 'M':                       # A month = 31 days (preserve previous behavior).
        return value * 31 * 24 * 60
    return None


def minutes_to_other_units(minutes: int):
    """Convert minutes to seconds/hours (preserve previous behavior)."""
    seconds = minutes * 60
    hours = minutes // 60 if minutes >= 60 else None
    return {'seconds': seconds, 'hours': hours}


# ====================== I/O layer: read with orjson / write atomically ======================
def load_json(path: Path):
    with open(path, 'rb') as f:
        return orjson.loads(f.read())


def save_json_atomic(path: Path, data) -> None:
    """Write safely: serialize -> temporary file in the same directory -> os.replace (atomic on POSIX).
    Preserve indent=4 and ensure_ascii=False to match the original file format (clean git diff)."""
    text = json.dumps(data, indent=4, ensure_ascii=False)
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)            # atomic
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ====================== Dialog: Add/Edit Timeframe ======================
class TimeframeDialog(QDialog):
    """Dialog for adding/editing a standard timeframe (ported from the previous timeframe_dialog)."""

    def __init__(self, parent, timeframes_data, edit_key=None):
        super().__init__(parent)
        self.timeframes_data = timeframes_data
        self.edit_key = edit_key
        self.result_payload = None
        self.setWindowTitle("Add Timeframe" if not edit_key else f"Edit Timeframe: {edit_key}")
        self.setMinimumWidth(380)

        form = QFormLayout(self)
        self.key_edit = QLineEdit()
        self.active_cb = QCheckBox("Active (Training/Features)")
        self.featured_cb = QCheckBox("Active Featured")
        self.prediction_cb = QCheckBox("Active Prediction (Output)")

        existing = (timeframes_data.get('timeframes', {}) or {}).get(edit_key) if edit_key else None
        if existing:
            self.key_edit.setText(edit_key)
            self.active_cb.setChecked(existing.get('active', False))
            self.featured_cb.setChecked(existing.get('active_featured', False))
            self.prediction_cb.setChecked(existing.get('active_prediction', False))

        form.addRow("Key (e.g. 1h, 30m, 1d, 1w, 1M):", self.key_edit)
        form.addRow(self.active_cb)
        form.addRow(self.featured_cb)
        form.addRow(self.prediction_cb)
        info = QLabel("The minutes/seconds/hours values will be calculated automatically.")
        info.setStyleSheet("color:#5aa9e6;")
        form.addRow(info)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _on_accept(self):
        key = self.key_edit.text().strip()
        if not key:
            QMessageBox.critical(self, "Error", "Please enter a key")
            return
        if not TF_KEY_RE.match(key):
            QMessageBox.critical(self, "Error", "Key must use a format such as: 1m, 1h, 1d, 1w, 1M")
            return
        tfs = self.timeframes_data.setdefault('timeframes', {})
        if key in tfs and key != self.edit_key:
            QMessageBox.critical(self, "Error", f"Key '{key}' already exists")
            return
        minutes = parse_timeframe_key(key)
        if minutes is None:
            QMessageBox.critical(self, "Error", "Invalid key")
            return
        units = minutes_to_other_units(minutes)
        data = {
            'active': self.active_cb.isChecked(),
            'active_featured': self.featured_cb.isChecked(),
            'active_prediction': self.prediction_cb.isChecked(),
            'minutes': minutes,
            'seconds': units['seconds'],
        }
        if units['hours'] and minutes % 60 == 0:
            data['hours'] = units['hours']
        self.result_payload = (key, data)
        self.accept()


# ====================== Dialog: Add/Edit Custom Timeframe ======================
class CustomTimeframeDialog(QDialog):
    """Dialog for adding/editing a custom timeframe (ported from the previous custom_timeframe_dialog)."""

    def __init__(self, parent, timeframes_data, edit_key=None):
        super().__init__(parent)
        self.timeframes_data = timeframes_data
        self.edit_key = edit_key
        self.result_payload = None
        self.setWindowTitle("Add Custom Timeframe" if not edit_key else f"Edit Custom Timeframe: {edit_key}")
        self.setMinimumWidth(440)

        form = QFormLayout(self)
        self.key_edit = QLineEdit()
        self.active_cb = QCheckBox("Active (Training/Features)")
        self.featured_cb = QCheckBox("Active Featured")
        self.prediction_cb = QCheckBox("Active Prediction (Output)")
        self.source_combo = QComboBox()
        self.source_combo.setEditable(True)
        self.source_combo.addItems(list((timeframes_data.get('timeframes', {}) or {}).keys()))

        ct = timeframes_data.get('custom_timeframes', {}) or {}
        existing = (ct.get('custom_intervals', {}) or {}).get(edit_key) if edit_key else None
        if existing:
            self.key_edit.setText(edit_key)
            self.active_cb.setChecked(existing.get('active', False))
            self.featured_cb.setChecked(existing.get('active_featured', False))
            self.prediction_cb.setChecked(existing.get('active_prediction', False))
            self.source_combo.setCurrentText(existing.get('source', ''))

        form.addRow("Key (e.g. 45m, 90m, 3h):", self.key_edit)
        form.addRow(self.active_cb)
        form.addRow(self.featured_cb)
        form.addRow(self.prediction_cb)
        form.addRow("Source:", self.source_combo)
        info = QLabel("Note: The custom timeframe must be evenly divisible by the source timeframe.\n"
                  "Example: 45m uses source 15m; 90m uses source 30m.")
        info.setWordWrap(True)
        info.setStyleSheet("color:#5aa9e6;")
        form.addRow(info)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _on_accept(self):
        key = self.key_edit.text().strip()
        source = self.source_combo.currentText().strip()
        if not key:
            QMessageBox.critical(self, "Error", "Please enter a key")
            return
        if not source:
            QMessageBox.critical(self, "Error", "Please select a source")
            return
        if not TF_KEY_RE.match(key):
            QMessageBox.critical(self, "Error", "Key must use a format such as: 45m, 90m, 3h")
            return
        ct = self.timeframes_data.setdefault('custom_timeframes', {'enable': False, 'custom_intervals': {}})
        intervals = ct.setdefault('custom_intervals', {})
        if key in intervals and key != self.edit_key:
            QMessageBox.critical(self, "Error", f"Key '{key}' already exists")
            return
        custom_minutes = parse_timeframe_key(key)
        if custom_minutes is None:
            QMessageBox.critical(self, "Error", "Invalid key")
            return
        tfs = self.timeframes_data.get('timeframes', {}) or {}
        if source not in tfs:
            QMessageBox.critical(self, "Error", "Invalid source")
            return
        source_minutes = tfs[source]['minutes']
        if custom_minutes % source_minutes != 0:
            QMessageBox.critical(self, "Error",
                                 f"Custom timeframe {key} ({custom_minutes}m) is not divisible by "
                                 f"source {source} ({source_minutes}m)")
            return
        data = {
            'active': self.active_cb.isChecked(),
            'active_featured': self.featured_cb.isChecked(),
            'active_prediction': self.prediction_cb.isChecked(),
            'minutes': custom_minutes,
            'source': source,
        }
        if custom_minutes >= 60 and custom_minutes % 60 == 0:
            data['hours'] = custom_minutes // 60
        self.result_payload = (key, data)
        self.accept()


# ====================== Main Window ======================
class UnifiedConfigManager(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pipeline Config Manager")
        self.resize(1280, 820)

        self.settings = QSettings("timeseries-ingestion-daemon", "ConfigManager")
        self.dark = self.settings.value("dark", True, type=bool)

        self._guard = False              # Block signal write-back while building the model.

        # Controller for continuous_fetch.py (see _start_fetch). The GUI only controls it;
        # all semaphore/async/hardening logic lives in api_fetch (running in the child process).
        self.proc = None
        self._paused = False
        self._outbuf = b""

        self.base_path = self.find_config_path()

        # Data (preserve field names from the previous version for easier comparison).
        self.exchange_data = {}
        self.historical_data = {}
        self.symbols_data = {}
        self.timeframes_data = {}
        self.continuous_data = {}

        self._build_ui()
        self.apply_theme(self.dark)
        self.load_all_configs()

    # ---------- Find config directory (port of find_config_path logic) ----------
    def find_config_path(self) -> Path:
        current_dir = Path(__file__).parent
        need = {'exchange_configs.json', 'historical_data_config.json', 'symbols_config.json'}
        for root, _dirs, files in os.walk(current_dir):
            if need.issubset(set(files)):
                return Path(root)
        folder = QFileDialog.getExistingDirectory(self, "Select the directory containing config files")
        return Path(folder) if folder else Path.cwd()

    # =================== Main UI layout ===================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 8)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_exchange_tab(), "Exchanges")
        self.tabs.addTab(self._build_historical_tab(), "Historical Data")
        self.tabs.addTab(self._build_symbols_tab(), "Symbols")
        self.tabs.addTab(self._build_timeframes_tab(), "Timeframes")
        self.tabs.addTab(self._build_custom_tab(), "Custom Timeframes")
        self.tabs.addTab(self._build_continuous_tab(), "Continuous Fetch")

        # Bottom button bar.
        bottom = QHBoxLayout()
        self.theme_btn = QPushButton("Dark / Light")
        self.theme_btn.clicked.connect(self.toggle_theme)
        bottom.addWidget(self.theme_btn)
        bottom.addStretch(1)
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self.load_all_configs)
        save_btn = QPushButton("Save All")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self.save_all)
        bottom.addWidget(reload_btn)
        bottom.addWidget(save_btn)
        root.addLayout(bottom)

        self.setStatusBar(QStatusBar())
        self.status("Initializing...")

    def status(self, msg: str):
        self.statusBar().showMessage(msg)

    # ---------------- Tab Exchanges ----------------
    def _build_exchange_tab(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        splitter = QSplitter(Qt.Horizontal)
        lay.addWidget(splitter)

        self.exchange_model = QStandardItemModel()
        self.exchange_model.setHorizontalHeaderLabels(["Exchange", "Active", "Rate Limit", "Settle (s)"])
        self.exchange_view = QTableView()
        self.exchange_view.setModel(self.exchange_model)
        self.exchange_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.exchange_view.setEditTriggers(QAbstractItemView.DoubleClicked)   # Only the Settle column is editable.
        self.exchange_view.verticalHeader().setVisible(False)
        self.exchange_view.horizontalHeader().setStretchLastSection(True)
        self.exchange_view.setAlternatingRowColors(True)
        self.exchange_view.setShowGrid(True)
        self.exchange_model.itemChanged.connect(self._on_exchange_item_changed)

        splitter.addWidget(self.exchange_view)

        # Details panel (read-only; no full editor, as requested).
        detail = QWidget()
        dl = QVBoxLayout(detail)
        dl.addWidget(QLabel("Details (read-only):"))
        self.exchange_detail = QPlainTextEdit()
        self.exchange_detail.setReadOnly(True)
        dl.addWidget(self.exchange_detail, 1)
        splitter.addWidget(detail)
        splitter.setSizes([560, 640])

        self.exchange_view.clicked.connect(self._show_exchange_detail)
        return w

    def _show_exchange_detail(self, index):
        row = index.row()
        name_item = self.exchange_model.item(row, 0)
        if not name_item:
            return
        name = name_item.text()
        cfg = self.exchange_data.get('exchange_configs', {}).get(name, {})
        self.exchange_detail.setPlainText(json.dumps(cfg, indent=4, ensure_ascii=False))

    def _on_exchange_item_changed(self, item):
        if self._guard or item.column() not in (1, 3):
            return
        name_item = self.exchange_model.item(item.row(), 0)
        name = name_item.text()
        cfg = self.exchange_data.get('exchange_configs', {}).get(name)
        if cfg is None:
            return
        if item.column() == 3:
            self._set_settle(name, cfg, item)
            return
        checked = item.checkState() == Qt.Checked
        cfg['active'] = checked
        self._guard = True
        self._paint_bool_item(item, checked)
        self._guard = False
        self.status(f"Exchange {name} {'enabled' if checked else 'disabled'}")

    def _set_settle(self, name, cfg, item):
        """Seconds this exchange needs after a close to serve the final candle (differs per exchange); must be >= 0."""
        try:
            value = float(item.text())
            if not 0 <= value <= 3600:
                raise ValueError
        except ValueError:
            self.status(f"Settle time of {name} must be a number of seconds between 0 and 3600")
        else:
            cfg['settle_seconds'] = int(value) if value.is_integer() else value
            self.status(f"Updated {name}: settle time {cfg['settle_seconds']}s")
        self._guard = True
        item.setText(str(cfg.get('settle_seconds', DEFAULT_SETTLE_SECONDS)))
        self._guard = False

    def refresh_exchange(self):
        self._guard = True
        self.exchange_model.removeRows(0, self.exchange_model.rowCount())
        for name, cfg in self.exchange_data.get('exchange_configs', {}).items():
            name_item = QStandardItem(name)
            name_item.setEditable(False)
            active_item = QStandardItem()
            active_item.setCheckable(True)
            active_item.setEditable(False)
            checked = bool(cfg.get('active', False))
            active_item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self._paint_bool_item(active_item, checked)
            rate_item = QStandardItem(str(cfg.get('rate_limit', 'N/A')))
            rate_item.setEditable(False)
            settle_item = QStandardItem(str(cfg.get('settle_seconds', DEFAULT_SETTLE_SECONDS)))
            self.exchange_model.appendRow([name_item, active_item, rate_item, settle_item])
        self.exchange_view.resizeColumnsToContents()
        self._guard = False

    # ---------------- Tab Historical Data ----------------
    def _build_historical_tab(self):
        w = QWidget()
        outer = QVBoxLayout(w)
        self.hist_scroll = QScrollArea()
        self.hist_scroll.setWidgetResizable(True)
        outer.addWidget(self.hist_scroll)
        self.hist_inner = QWidget()
        self.hist_form = QFormLayout(self.hist_inner)
        self.hist_scroll.setWidget(self.hist_inner)
        return w

    def refresh_historical(self):
        # Rebuild the form only on load/reload, NOT on every operation.
        while self.hist_form.rowCount():
            self.hist_form.removeRow(0)
        self._build_hist_widgets(self.historical_data, "")

    def _build_hist_widgets(self, data, path):
        for key, value in data.items():
            cur = f"{path}.{key}" if path else key
            if isinstance(value, dict) and 'value' in value and 'type' in value:
                self.hist_form.addRow(f"{key}:", self._make_value_widget(cur, value['value'], value['type']))
            elif isinstance(value, dict):
                header = QLabel(key)
                header.setStyleSheet("color:#5aa9e6; font-weight:bold; margin-top:6px;")
                self.hist_form.addRow(header)
                self._build_hist_widgets(value, cur)
            else:
                self.hist_form.addRow(f"{key}:", self._make_value_widget(cur, value, type(value).__name__))

    def _make_value_widget(self, path, value, vtype):
        if vtype == 'bool':
            cb = QCheckBox()
            cb.setChecked(bool(value))
            cb.toggled.connect(lambda checked, p=path: self._set_hist(p, bool(checked)))
            return cb
        if vtype == 'int':
            sp = QSpinBox()
            sp.setRange(-2_000_000_000, 2_000_000_000)
            sp.setValue(int(value))
            sp.valueChanged.connect(lambda v, p=path: self._set_hist(p, int(v)))
            return sp
        if vtype == 'float':
            sp = QDoubleSpinBox()
            sp.setRange(-1e12, 1e12)
            sp.setDecimals(8)
            sp.setValue(float(value))
            sp.valueChanged.connect(lambda v, p=path: self._set_hist(p, float(v)))
            return sp
        le = QLineEdit(str(value))
        le.editingFinished.connect(lambda w=le, p=path: self._set_hist(p, w.text()))
        return le

    def _set_hist(self, path, new_value):
        try:
            self._set_nested_value(self.historical_data, path.split('.'), new_value)
            self.status(f"Updated: {path} = {new_value}")
        except Exception as e:
            self.status(f"Failed to update {path}: {e}")

    @staticmethod
    def _set_nested_value(data, path, value):
        for key in path[:-1]:
            data = data[key]
        node = data[path[-1]]
        if isinstance(node, dict) and 'value' in node:
            node['value'] = value
        else:
            data[path[-1]] = value

    # ---------------- Tab Symbols ----------------
    def _build_symbols_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        # Add-button row.
        add_row = QHBoxLayout()
        for text, fn in [("Add Market", self.add_market),
                 ("Add Symbols Config", self.add_symbols_config),
                 ("Add Symbols", self.add_symbols),
                 ("Add Variant", self.add_variant)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            add_row.addWidget(b)
        add_row.addStretch(1)
        lay.addLayout(add_row)

        # Edit/delete and search row.
        edit_row = QHBoxLayout()
        edit_btn = QPushButton("Edit")
        edit_btn.clicked.connect(self.edit_symbol_item)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(self.delete_symbol_item)
        edit_row.addWidget(edit_btn)
        edit_row.addWidget(del_btn)
        edit_row.addStretch(1)
        edit_row.addWidget(QLabel("Search:"))
        self.symbol_search = QLineEdit()
        self.symbol_search.setFixedWidth(240)
        self.symbol_search.textChanged.connect(self._on_symbol_filter)
        edit_row.addWidget(self.symbol_search)
        lay.addLayout(edit_row)

        # Tree + proxy (search filter; do NOT rebuild the model).
        self.symbols_model = QStandardItemModel()
        self.symbols_model.setHorizontalHeaderLabels(["Symbol / Variant", "Active"])
        self.symbols_proxy = QSortFilterProxyModel()
        self.symbols_proxy.setSourceModel(self.symbols_model)
        self.symbols_proxy.setRecursiveFilteringEnabled(True)
        self.symbols_proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.symbols_proxy.setFilterKeyColumn(0)

        self.symbols_view = QTreeView()
        self.symbols_view.setModel(self.symbols_proxy)
        self.symbols_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.symbols_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.symbols_view.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.symbols_view.setAlternatingRowColors(True)
        self.symbols_view.setUniformRowHeights(True)
        self.symbols_model.itemChanged.connect(self._on_symbol_item_changed)
        lay.addWidget(self.symbols_view, 1)
        return w

    def _on_symbol_filter(self, text):
        self.symbols_proxy.setFilterFixedString(text)
        if text:
            self.symbols_view.expandAll()

    def refresh_symbols(self):
        self._guard = True
        self.symbols_model.removeRows(0, self.symbols_model.rowCount())
        root = self.symbols_model.invisibleRootItem()
        for m_name, m_data in self.symbols_data.get('market', {}).items():
            m_row = self._make_symbol_row(m_name, m_data, 1, [m_name])
            root.appendRow(m_row)
            for c_name, c_data in m_data.get('symbols_config', {}).items():
                c_row = self._make_symbol_row(c_name, c_data, 2, [m_name, c_name])
                m_row[0].appendRow(c_row)
                for s_name, s_data in c_data.get('symbols', {}).items():
                    s_row = self._make_symbol_row(s_name, s_data, 3, [m_name, c_name, s_name])
                    c_row[0].appendRow(s_row)
                    for v_name, v_data in s_data.get('variants', {}).items():
                        v_row = self._make_symbol_row(v_name, v_data, 4,
                                                      [m_name, c_name, s_name, v_name])
                        s_row[0].appendRow(v_row)
        self.symbols_view.expandAll()
        self._guard = False

    def _make_symbol_row(self, name, node, level, keys):
        # NOTE: Qt copies Python dicts in setData; do NOT store node/parent references.
        # Store only the key path (list of strings) and navigate the LIVE data when needed.
        meta = {'keys': list(keys), 'level': level}
        # Market defaults to active=True when missing (preserve previous behavior); all others default to False.
        default_active = True if level == 1 else False
        checked = bool(node.get('active', default_active))
        name_item = QStandardItem(name)
        name_item.setEditable(False)
        name_item.setData(meta, ROLE_META)
        self._paint_symbol_name(name_item, checked)      # Color the ENTIRE row: green=true / red=false.
        active_item = QStandardItem()
        active_item.setCheckable(True)
        active_item.setEditable(False)
        active_item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        active_item.setData(meta, ROLE_META)
        self._paint_bool_item(active_item, checked)
        return [name_item, active_item]

    def _paint_symbol_name(self, name_item, checked):
        # Color the name column background green/red (keep the text equal to the symbol name).
        name_item.setBackground(GREEN if checked else RED)
        name_item.setForeground(GREEN_FG if checked else RED_FG)

    def _resolve_symbol(self, keys):
        """Navigate DIRECTLY through the live data -> (node, parent_container, key)."""
        market = self.symbols_data['market']
        parent = market
        node = market[keys[0]]
        if len(keys) >= 2:
            parent = node['symbols_config']; node = parent[keys[1]]
        if len(keys) >= 3:
            parent = node['symbols']; node = parent[keys[2]]
        if len(keys) >= 4:
            parent = node['variants']; node = parent[keys[3]]
        return node, parent, keys[-1]

    def _on_symbol_item_changed(self, item):
        if self._guard or item.column() != 1:
            return
        meta = item.data(ROLE_META)
        if not meta:
            return
        node, _parent, key = self._resolve_symbol(meta['keys'])
        checked = item.checkState() == Qt.Checked
        node['active'] = checked
        self._guard = True
        self._paint_bool_item(item, checked)
        name_item = self.symbols_model.itemFromIndex(item.index().siblingAtColumn(0))
        if name_item is not None:
            self._paint_symbol_name(name_item, checked)  # Keep the name-column color in sync for this row.
        self._guard = False
        self.status(f"{key} {'enabled' if checked else 'disabled'}")

    def _selected_symbol_meta(self):
        idx = self.symbols_view.currentIndex()
        if not idx.isValid():
            return None
        src = self.symbols_proxy.mapToSource(idx)
        item = self.symbols_model.itemFromIndex(src.siblingAtColumn(0))
        return item.data(ROLE_META) if item else None

    def add_market(self):
        name, ok = QInputDialog.getText(self, "Add Market", "Enter a market name:")
        if not ok or not name:
            return
        name = name.title()
        market = self.symbols_data.setdefault('market', {})
        if name in market:
            QMessageBox.warning(self, "Warning", f"Market '{name}' already exists!")
            return
        market[name] = {'active': True, 'symbols_config': {}}
        self.refresh_symbols()
        self.status(f"Added market: {name}")

    def add_symbols_config(self):
        meta = self._selected_symbol_meta()
        if not meta or meta['level'] != 1:
            QMessageBox.warning(self, "Selection Required", "Select a market before adding a Symbols Config!")
            return
        name, ok = QInputDialog.getText(self, "Add Symbols Config", "Enter a name (e.g. BTC, ETH):")
        if not ok or not name:
            return
        name = name.upper()
        node, _p, _k = self._resolve_symbol(meta['keys'])
        container = node['symbols_config']
        if name in container:
            QMessageBox.warning(self, "Warning", f"Symbols Config '{name}' already exists!")
            return
        container[name] = {'active': False, 'symbols': {}}
        self.refresh_symbols()
        self.status(f"Added symbols config: {name}")

    def add_symbols(self):
        meta = self._selected_symbol_meta()
        if not meta or meta['level'] != 2:
            QMessageBox.warning(self, "Selection Required", "Select a Symbols Config before adding symbols!")
            return
        name, ok = QInputDialog.getText(self, "Add Symbols", "Enter a symbol name (e.g. BTCUSD):")
        if not ok or not name:
            return
        name = name.upper()
        node, _p, _k = self._resolve_symbol(meta['keys'])
        container = node['symbols']
        if name in container:
            QMessageBox.warning(self, "Warning", f"Symbol '{name}' already exists!")
            return
        container[name] = {'active': True, 'variants': {}}
        self.refresh_symbols()
        self.status(f"Added symbol: {name}")

    def add_variant(self):
        meta = self._selected_symbol_meta()
        if not meta or meta['level'] != 3:
            QMessageBox.warning(self, "Selection Required", "Select a symbol before adding a variant!")
            return
        name, ok = QInputDialog.getText(self, "Add Variant", "Enter a variant name:")
        if not ok or not name:
            return
        node, _p, _k = self._resolve_symbol(meta['keys'])
        container = node['variants']
        if name in container:
            QMessageBox.warning(self, "Warning", f"Variant '{name}' already exists!")
            return
        container[name] = {'active': True}
        self.refresh_symbols()
        self.status(f"Added variant: {name}")

    def edit_symbol_item(self):
        meta = self._selected_symbol_meta()
        if not meta:
            self.status("Select an item to edit")
            return
        _node, parent, old = self._resolve_symbol(meta['keys'])
        new, ok = QInputDialog.getText(self, "Edit Name", "Enter a new name:", text=old)
        if not ok or not new or new == old:
            return
        new = new.upper() if meta['level'] >= 2 else new.title()
        if new in parent:
            QMessageBox.warning(self, "Warning", f"Name '{new}' already exists!")
            return
        # Rename the key while PRESERVING order: build a new dict, then replace contents in place.
        rebuilt = {(new if k == old else k): v for k, v in parent.items()}
        parent.clear()
        parent.update(rebuilt)
        self.refresh_symbols()
        self.status(f"Renamed: {old} → {new}")

    def delete_symbol_item(self):
        meta = self._selected_symbol_meta()
        if not meta:
            self.status("Select an item to delete")
            return
        _node, parent, key = self._resolve_symbol(meta['keys'])
        if QMessageBox.question(self, "Confirm Delete", f"Are you sure you want to delete '{key}'?") \
                != QMessageBox.Yes:
            return
        parent.pop(key, None)
        self.refresh_symbols()
        self.status(f"Deleted: {key}")

    # ---------------- Tab Timeframes ----------------
    def _build_timeframes_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        ctrl = QHBoxLayout()
        for text, fn in [("Add", self.add_timeframe), ("Edit", self.edit_timeframe),
                 ("Delete", self.delete_timeframe)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            ctrl.addWidget(b)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.tf_model = QStandardItemModel()
        self.tf_model.setHorizontalHeaderLabels(
            ["Key", "Active", "Featured", "Prediction", "Minutes", "Seconds", "Hours"])
        self.tf_view = QTableView()
        self.tf_view.setModel(self.tf_model)
        self.tf_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tf_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tf_view.verticalHeader().setVisible(False)
        self.tf_view.horizontalHeader().setStretchLastSection(True)
        self.tf_view.setAlternatingRowColors(True)
        self.tf_view.setShowGrid(True)
        self.tf_view.doubleClicked.connect(self.edit_timeframe)
        self.tf_model.itemChanged.connect(self._on_tf_item_changed)
        lay.addWidget(self.tf_view, 1)
        return w

    def refresh_timeframes(self):
        self._guard = True
        self.tf_model.removeRows(0, self.tf_model.rowCount())
        items = sorted((self.timeframes_data.get('timeframes', {}) or {}).items(),
                       key=lambda x: x[1].get('minutes', 0))
        for key, val in items:
            self.tf_model.appendRow(self._tf_row(key, val, 'timeframes'))
        self.tf_view.resizeColumnsToContents()
        self._guard = False

    def _tf_row(self, key, val, kind, extra_col='seconds'):
        meta = {'key': key, 'kind': kind}
        key_item = QStandardItem(key)
        key_item.setEditable(False)
        key_item.setData(meta, ROLE_META)
        row = [key_item]
        for field in ('active', 'active_featured', 'active_prediction'):
            it = QStandardItem()
            it.setCheckable(True)
            it.setEditable(False)
            checked = bool(val.get(field, False))
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            it.setData(meta, ROLE_META)
            self._paint_bool_item(it, checked)
            row.append(it)
        minutes = QStandardItem(str(val.get('minutes', 0)))
        minutes.setEditable(False)
        extra = QStandardItem(str(val.get(extra_col, '')))
        extra.setEditable(False)
        hours = QStandardItem(str(val.get('hours', '')))
        hours.setEditable(False)
        row += [minutes, extra, hours]
        return row

    def _on_tf_item_changed(self, item):
        if self._guard or item.column() not in (1, 2, 3):
            return
        meta = item.data(ROLE_META)
        if not meta:
            return
        field = {1: 'active', 2: 'active_featured', 3: 'active_prediction'}[item.column()]
        checked = item.checkState() == Qt.Checked
        store = (self.timeframes_data['custom_timeframes']['custom_intervals']
                 if meta['kind'] == 'custom' else self.timeframes_data['timeframes'])
        if meta['key'] in store:
            store[meta['key']][field] = checked
            self._guard = True
            self._paint_bool_item(item, checked)
            self._guard = False
            self.status(f"{field} {'enabled' if checked else 'disabled'} for '{meta['key']}'")

    def add_timeframe(self):
        dlg = TimeframeDialog(self, self.timeframes_data)
        if dlg.exec() == QDialog.Accepted and dlg.result_payload:
            key, data = dlg.result_payload
            tfs = self.timeframes_data.setdefault('timeframes', {})
            tfs[key] = data
            self.timeframes_data['timeframes'] = dict(
                sorted(tfs.items(), key=lambda x: x[1].get('minutes', 0)))
            self.refresh_timeframes()
            self.status(f"Added timeframe '{key}'")

    def edit_timeframe(self, *args):
        idx = self.tf_view.currentIndex()
        if not idx.isValid():
            self.status("Select a timeframe to edit")
            return
        key = self.tf_model.item(idx.row(), 0).text()
        dlg = TimeframeDialog(self, self.timeframes_data, edit_key=key)
        if dlg.exec() == QDialog.Accepted and dlg.result_payload:
            new_key, data = dlg.result_payload
            tfs = self.timeframes_data['timeframes']
            if key in tfs:
                del tfs[key]
            tfs[new_key] = data
            self.timeframes_data['timeframes'] = dict(
                sorted(tfs.items(), key=lambda x: x[1].get('minutes', 0)))
            self.refresh_timeframes()
            self.status(f"Updated timeframe '{new_key}'")

    def delete_timeframe(self):
        idx = self.tf_view.currentIndex()
        if not idx.isValid():
            self.status("Select a timeframe to delete")
            return
        key = self.tf_model.item(idx.row(), 0).text()
        if QMessageBox.question(self, "Confirm", f"Delete timeframe '{key}'?") != QMessageBox.Yes:
            return
        self.timeframes_data.get('timeframes', {}).pop(key, None)
        self.refresh_timeframes()
        self.status(f"Deleted timeframe '{key}'")

    # ---------------- Tab Custom Timeframes ----------------
    def _build_custom_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.custom_enable = QCheckBox("Enable Custom Timeframes")
        self.custom_enable.toggled.connect(self._on_custom_enable)
        lay.addWidget(self.custom_enable)

        ctrl = QHBoxLayout()
        for text, fn in [("Add", self.add_custom_timeframe), ("Edit", self.edit_custom_timeframe),
                 ("Delete", self.delete_custom_timeframe)]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            ctrl.addWidget(b)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.custom_model = QStandardItemModel()
        self.custom_model.setHorizontalHeaderLabels(
            ["Key", "Active", "Featured", "Prediction", "Minutes", "Source", "Hours"])
        self.custom_view = QTableView()
        self.custom_view.setModel(self.custom_model)
        self.custom_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.custom_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.custom_view.verticalHeader().setVisible(False)
        self.custom_view.horizontalHeader().setStretchLastSection(True)
        self.custom_view.setAlternatingRowColors(True)
        self.custom_view.setShowGrid(True)
        self.custom_view.doubleClicked.connect(self.edit_custom_timeframe)
        self.custom_model.itemChanged.connect(self._on_tf_item_changed)
        lay.addWidget(self.custom_view, 1)
        return w

    def _on_custom_enable(self, checked):
        if self._guard:
            return
        ct = self.timeframes_data.setdefault('custom_timeframes', {'enable': False, 'custom_intervals': {}})
        ct['enable'] = bool(checked)
        self.status("Updated Custom Timeframes status")

    def refresh_custom(self):
        self._guard = True
        ct = self.timeframes_data.get('custom_timeframes', {}) or {}
        self.custom_enable.setChecked(bool(ct.get('enable', False)))
        self.custom_model.removeRows(0, self.custom_model.rowCount())
        items = sorted((ct.get('custom_intervals', {}) or {}).items(),
                       key=lambda x: x[1].get('minutes', 0))
        for key, val in items:
            self.custom_model.appendRow(self._tf_row(key, val, 'custom', extra_col='source'))
        self.custom_view.resizeColumnsToContents()
        self._guard = False

    def add_custom_timeframe(self):
        dlg = CustomTimeframeDialog(self, self.timeframes_data)
        if dlg.exec() == QDialog.Accepted and dlg.result_payload:
            key, data = dlg.result_payload
            ct = self.timeframes_data.setdefault('custom_timeframes',
                                                 {'enable': False, 'custom_intervals': {}})
            intervals = ct.setdefault('custom_intervals', {})
            intervals[key] = data
            ct['custom_intervals'] = dict(sorted(intervals.items(),
                                                 key=lambda x: x[1].get('minutes', 0)))
            self.refresh_custom()
            self.status(f"Added custom timeframe '{key}'")

    def edit_custom_timeframe(self, *args):
        idx = self.custom_view.currentIndex()
        if not idx.isValid():
            self.status("Select a custom timeframe to edit")
            return
        key = self.custom_model.item(idx.row(), 0).text()
        dlg = CustomTimeframeDialog(self, self.timeframes_data, edit_key=key)
        if dlg.exec() == QDialog.Accepted and dlg.result_payload:
            new_key, data = dlg.result_payload
            intervals = self.timeframes_data['custom_timeframes']['custom_intervals']
            if key in intervals:
                del intervals[key]
            intervals[new_key] = data
            self.timeframes_data['custom_timeframes']['custom_intervals'] = dict(
                sorted(intervals.items(), key=lambda x: x[1].get('minutes', 0)))
            self.refresh_custom()
            self.status(f"Updated custom timeframe '{new_key}'")

    def delete_custom_timeframe(self):
        idx = self.custom_view.currentIndex()
        if not idx.isValid():
            self.status("Select a custom timeframe to delete")
            return
        key = self.custom_model.item(idx.row(), 0).text()
        if QMessageBox.question(self, "Confirm", f"Delete custom timeframe '{key}'?") != QMessageBox.Yes:
            return
        self.timeframes_data.get('custom_timeframes', {}).get('custom_intervals', {}).pop(key, None)
        self.refresh_custom()
        self.status(f"Deleted custom timeframe '{key}'")

    # ---------------- Continuous Fetch tab (NEW) ----------------
    def _build_continuous_tab(self):
        w = QWidget()
        outer = QVBoxLayout(w)

        # --- Group 1: Daemon configuration (woken by candle closes, no polling interval) ---
        box = QGroupBox("Configuration (continuous_fetch_mode.json)")
        form = QFormLayout(box)
        self.cont_spins = {}
        for name, label in (
            ('retry_max_seconds', "Longest retry back-off (s):"),
            ('rss_restart_mb', "RSS ceiling that restarts the daemon (MB, 0 = off):"),
        ):
            self.cont_spins[name] = self._cont_spin(name)
            form.addRow(label, self.cont_spins[name])
        outer.addWidget(box)

        # --- Group 2: continuous_fetch.py process controls ---
        ctrl = QGroupBox("Process Controls (continuous_fetch.py)")
        cl = QVBoxLayout(ctrl)
        row = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start")
        self.btn_start.setObjectName("primary")
        self.btn_pause = QPushButton("Pause")
        self.btn_resume = QPushButton("Resume")
        self.btn_stop = QPushButton("Exit")
        self.btn_start.clicked.connect(self._start_fetch)
        self.btn_pause.clicked.connect(self._pause_fetch)
        self.btn_resume.clicked.connect(self._resume_fetch)
        self.btn_stop.clicked.connect(self._stop_fetch)
        for b in (self.btn_start, self.btn_pause, self.btn_resume, self.btn_stop):
            row.addWidget(b)
        row.addStretch(1)
        self.proc_status = QLabel("● Stopped")
        row.addWidget(self.proc_status)
        cl.addLayout(row)
        outer.addWidget(ctrl)

        # --- Group 3: Real-time log ---
        log_box = QGroupBox("Log")
        ll = QVBoxLayout(log_box)
        top = QHBoxLayout()
        self.autoscroll_cb = QCheckBox("Auto-scroll")
        self.autoscroll_cb.setChecked(True)
        clear_btn = QPushButton("Clear Log")
        clear_btn.clicked.connect(lambda: self.log_view.clear())
        top.addWidget(self.autoscroll_cb)
        top.addStretch(1)
        top.addWidget(clear_btn)
        ll.addLayout(top)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)     # ring buffer → RAM bounded
        mono = QFont("Monospace"); mono.setStyleHint(QFont.TypeWriter); mono.setPointSize(10)
        self.log_view.setFont(mono)
        ll.addWidget(self.log_view, 1)
        outer.addWidget(log_box, 1)

        self._update_proc_buttons()
        return w

    # ---------------- continuous_fetch process controls ----------------
    def _fetch_running(self):
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def _append_log(self, text):
        if text == "":
            return
        self.log_view.appendPlainText(text)
        if self.autoscroll_cb.isChecked():
            sb = self.log_view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _start_fetch(self):
        if self._fetch_running():
            return                                   # Semaphore = 1: do not run overlapping instances.
        errs = self.validate_before_save()
        if errs:
            QMessageBox.critical(self, "Cannot Start — Validation Error",
                                 "\n".join(f"• {e}" for e in errs))
            return
        self.save_all()                              # The child process reads config FROM DISK.
        # Run with `-m` and cwd = repo root: the daemon uses absolute package imports,
        # so cwd must be the PARENT directory of `ingestion/`, not the package directory itself.
        project_root = Path(__file__).resolve().parent.parent
        module = "ingestion.continuous_fetch"
        self._outbuf = b""
        self._paused = False
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")          # Real-time logs; disable block buffering.
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(project_root))
        self.proc.readyReadStandardOutput.connect(self._read_proc)
        self.proc.finished.connect(self._on_proc_finished)
        self.proc.errorOccurred.connect(self._on_proc_error)
        self._append_log(f"$ {sys.executable} -m {module}")
        self.proc.start(sys.executable, ["-m", module])
        self._update_proc_buttons()
        self.status("Started continuous_fetch")

    def _read_proc(self):
        if self.proc is None:
            return
        self._outbuf += bytes(self.proc.readAllStandardOutput())
        if b"\n" not in self._outbuf:
            return
        *lines, self._outbuf = self._outbuf.split(b"\n")  # Keep the incomplete trailing fragment.
        self._append_log(b"\n".join(lines).decode("utf-8", "replace"))

    def _send_signal(self, sig, note):
        if not self._fetch_running():
            return
        pid = self.proc.processId()
        if pid <= 0:                                 # GUARD: prevent os.kill(0/-1) from signaling the process group.
            return
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, OSError) as e:   # The process may have just exited.
            self._append_log(f"[GUI] Failed to send signal: {e}")
            return
        self.status(note)

    def _pause_fetch(self):
        self._send_signal(signal.SIGUSR1, "Pause signal sent")
        self._paused = True
        self._update_proc_buttons()

    def _resume_fetch(self):
        self._send_signal(signal.SIGUSR2, "Resume signal sent")
        self._paused = False
        self._update_proc_buttons()

    def _stop_fetch(self):
        self._send_signal(signal.SIGTERM, "Exit signal sent")

    def _on_proc_finished(self, code, status):
        if self._outbuf:                             # Flush the remaining trailing fragment.
            self._append_log(self._outbuf.decode("utf-8", "replace"))
            self._outbuf = b""
        self._append_log(f"[GUI] Process exited (exit code {code}).")
        self.proc = None
        self._paused = False
        self._update_proc_buttons()

    def _on_proc_error(self, err):
        self._append_log(f"[GUI] Process error: {err}")
        if not self._fetch_running():
            self.proc = None
            self._paused = False
            self._update_proc_buttons()

    def _update_proc_buttons(self):
        running = self._fetch_running()
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running and not self._paused)
        self.btn_resume.setEnabled(running and self._paused)
        self.btn_stop.setEnabled(running)
        if not running:
            self.proc_status.setText("● Stopped")
            self.proc_status.setStyleSheet("color:#a0a4ab;")
        elif self._paused:
            self.proc_status.setText(f"● Paused (PID {self.proc.processId()})")
            self.proc_status.setStyleSheet("color:#e0b050;")
        else:
            self.proc_status.setText(f"● Running (PID {self.proc.processId()})")
            self.proc_status.setStyleSheet("color:#7ee2a8;")

    def closeEvent(self, event):
        # If closing while running, ask first and shut down cleanly (SIGTERM -> SIGKILL fallback).
        if self._fetch_running():
            r = QMessageBox.question(
                self, "continuous_fetch is running",
                "The fetch process is running. Stop it and exit?",
                QMessageBox.Yes | QMessageBox.No)
            if r != QMessageBox.Yes:
                event.ignore()
                return
            pid = self.proc.processId()
            if pid > 0:
                try:
                    os.kill(pid, signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass
            if self.proc is not None and not self.proc.waitForFinished(3000):
                self.proc.kill()                     # SIGKILL fallback — prevent an orphan process.
                self.proc.waitForFinished(2000)
        event.accept()

    def _cont_spin(self, name):
        sp = QSpinBox()
        sp.setRange(0, 2_000_000_000)
        sp.valueChanged.connect(lambda v, n=name: self._set_continuous(n, int(v)))
        return sp

    def _set_continuous(self, name, value):
        if self._guard:
            return
        fm = self.continuous_data.setdefault('fetch_mode', {})
        node = fm.setdefault(name, {'name': name, 'value': value})
        node['value'] = value
        self.status(f"Updated continuous.{name} = {value}")

    def refresh_continuous(self):
        self._guard = True
        fm = self.continuous_data.get('fetch_mode', {}) or {}
        for name, spin in self.cont_spins.items():
            spin.setValue(int(fm.get(name, {}).get('value', 0)))
        self._guard = False

    # =================== Load / Save ===================
    def load_all_configs(self):
        try:
            self.exchange_data = load_json(self.base_path / CONFIG_FILES['exchange'])
            self.historical_data = load_json(self.base_path / CONFIG_FILES['historical'])
            self.symbols_data = load_json(self.base_path / CONFIG_FILES['symbols'])
            self.timeframes_data = load_json(self.base_path / CONFIG_FILES['timeframes'])
            self.continuous_data = load_json(self.base_path / CONFIG_FILES['continuous'])
        except Exception as e:
            QMessageBox.critical(self, "Config Load Error", str(e))
            self.status(f"Could not load config: {e}")
            return
        self.refresh_exchange()
        self.refresh_historical()
        self.refresh_symbols()
        self.refresh_timeframes()
        self.refresh_custom()
        self.refresh_continuous()
        self.status("All config files loaded successfully!")

    def validate_before_save(self):
        """Perform lightweight defensive validation before writing. Return a list of errors."""
        errors = []
        tfs = self.timeframes_data.get('timeframes', {}) or {}
        for key, val in tfs.items():
            if not TF_KEY_RE.match(key):
                errors.append(f"Invalid timeframe key format: '{key}'")
            if 'minutes' not in val:
                errors.append(f"Timeframe '{key}' is missing 'minutes'")
        ct = self.timeframes_data.get('custom_timeframes', {}) or {}
        for key, val in (ct.get('custom_intervals', {}) or {}).items():
            if not TF_KEY_RE.match(key):
                errors.append(f"Invalid custom TF key format: '{key}'")
            src = val.get('source')
            if src not in tfs:
                errors.append(f"Custom TF '{key}' references missing source '{src}'")
            elif val.get('minutes', 0) % tfs[src]['minutes'] != 0:
                errors.append(f"Custom TF '{key}' is not divisible by source '{src}'")
        return errors

    def save_all(self):
        errors = self.validate_before_save()
        if errors:
            QMessageBox.critical(self, "Cannot Save — Validation Errors",
                                 "\n".join(f"• {e}" for e in errors))
            self.status("Save blocked due to validation errors.")
            return
        targets = [
            (CONFIG_FILES['exchange'], self.exchange_data),
            (CONFIG_FILES['historical'], self.historical_data),
            (CONFIG_FILES['symbols'], self.symbols_data),
            (CONFIG_FILES['timeframes'], self.timeframes_data),
            (CONFIG_FILES['continuous'], self.continuous_data),
        ]
        failed = []
        for fname, data in targets:
            try:
                save_json_atomic(self.base_path / fname, data)
            except Exception as e:
                failed.append(f"{fname}: {e}")
        if failed:
            QMessageBox.critical(self, "Save Error", "\n".join(failed))
            self.status("One or more files failed to save.")
        else:
            self.status("All config files saved successfully (atomic)!")

    # =================== Theme ===================
    def _paint_bool_item(self, item, checked):
        item.setBackground(GREEN if checked else RED)
        item.setForeground(GREEN_FG if checked else RED_FG)
        item.setText("  True" if checked else "  False")
        item.setTextAlignment(Qt.AlignCenter)

    def toggle_theme(self):
        self.dark = not self.dark
        self.settings.setValue("dark", self.dark)
        self.apply_theme(self.dark)

    def apply_theme(self, dark: bool):
        app = QApplication.instance()
        app.setStyle(QStyleFactory.create("Fusion"))
        pal = QPalette()
        if dark:
            base = QColor(30, 31, 34)
            alt = QColor(38, 40, 44)
            text = QColor(220, 223, 228)
            accent = QColor(64, 132, 214)
            pal.setColor(QPalette.Window, base)
            pal.setColor(QPalette.WindowText, text)
            pal.setColor(QPalette.Base, QColor(24, 25, 28))
            pal.setColor(QPalette.AlternateBase, alt)
            pal.setColor(QPalette.Text, text)
            pal.setColor(QPalette.Button, alt)
            pal.setColor(QPalette.ButtonText, text)
            pal.setColor(QPalette.Highlight, accent)
            pal.setColor(QPalette.HighlightedText, Qt.white)
            pal.setColor(QPalette.ToolTipBase, base)
            pal.setColor(QPalette.ToolTipText, text)
            qss = """
            QWidget { font-size: 13px; }
            QTabWidget::pane { border: 1px solid #3a3d42; border-radius: 6px; }
            QTabBar::tab { background:#2b2d31; padding:8px 16px; margin-right:2px;
                           border-top-left-radius:6px; border-top-right-radius:6px; }
            QTabBar::tab:selected { background:#4084d6; color:white; }
            QPushButton { background:#34373d; border:1px solid #45484f; border-radius:6px;
                          padding:6px 14px; }
            QPushButton:hover { background:#3e424a; }
            QPushButton#primary { background:#2e7d46; border:1px solid #2e7d46; font-weight:bold; }
            QPushButton#primary:hover { background:#359152; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
                background:#1d1e21; border:1px solid #45484f; border-radius:5px; padding:4px; }
            QHeaderView::section { background:#2b2d31; padding:6px;
                                   border:none; border-right:1px solid #45484f;
                                   border-bottom:1px solid #45484f; }
            QTableView { gridline-color:#4a4e55; alternate-background-color:#23252a;
                         selection-background-color:#345a8a; }
            QTreeView { alternate-background-color:#23252a;
                        selection-background-color:#345a8a; }
            QTreeView::item { border-right:1px solid #3a3d42;
                              border-bottom:1px solid #2c2f34; padding:2px 0; }
            """
        else:
            pal = app.style().standardPalette()
            qss = """
            QPushButton#primary { background:#2e7d46; color:white; font-weight:bold;
                                  border-radius:6px; padding:6px 14px; }
            QTabBar::tab:selected { color:#1565c0; }
            QHeaderView::section { border-right:1px solid #c0c4cc;
                                   border-bottom:1px solid #c0c4cc; padding:6px; }
            QTableView { gridline-color:#c0c4cc; alternate-background-color:#f2f4f7; }
            QTreeView { alternate-background-color:#f2f4f7; }
            QTreeView::item { border-right:1px solid #dde0e5;
                              border-bottom:1px solid #eceef1; padding:2px 0; }
            """
        app.setPalette(pal)
        app.setStyleSheet(qss)
        # Repaint boolean colors to match the theme (foreground depends on the theme).
        if hasattr(self, 'exchange_model'):
            self.refresh_exchange()
            self.refresh_symbols()
            self.refresh_timeframes()
            self.refresh_custom()


def main():
    app = QApplication(sys.argv)
    win = UnifiedConfigManager()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
