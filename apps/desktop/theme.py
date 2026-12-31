THEME_DARK = "dark"
THEME_LIGHT = "light"

_DARK_TOKENS = {
    "bg_canvas": "#0D1117",
    "bg_rail": "#11161F",
    "bg_surface": "#161C26",
    "bg_elevated": "#1E2633",
    "bg_input": "#121720",
    "border": "#2A3444",
    "border_focus": "#E5A93B",
    "text_primary": "#EEF2F7",
    "text_secondary": "#98A4B5",
    "text_muted": "#6B778A",
    "accent": "#E5A93B",
    "accent_hover": "#F2BE5C",
    "accent_text": "#12151C",
    "user_bubble": "#222C3C",
    "leon_bubble": "#18202C",
    "ok": "#3DD68C",
    "warn": "#F2B649",
    "danger": "#F06A6A",
    "danger_bg": "#321B20",
}

_LIGHT_TOKENS = {
    "bg_canvas": "#F6F5F0",
    "bg_rail": "#EDEBE3",
    "bg_surface": "#FFFFFF",
    "bg_elevated": "#F1EFE8",
    "bg_input": "#FFFFFF",
    "border": "#D9D5C9",
    "border_focus": "#B87A14",
    "text_primary": "#1A202C",
    "text_secondary": "#525D6D",
    "text_muted": "#7C8696",
    "accent": "#B87A14",
    "accent_hover": "#9E660E",
    "accent_text": "#FFFFFF",
    "user_bubble": "#EAE6DA",
    "leon_bubble": "#FFFFFF",
    "ok": "#1F8A5B",
    "warn": "#B7791F",
    "danger": "#C53030",
    "danger_bg": "#FDECEC",
}


def get_theme_tokens(theme: str) -> dict[str, str]:
    return _LIGHT_TOKENS if theme == THEME_LIGHT else _DARK_TOKENS


def get_stylesheet(theme: str = THEME_DARK) -> str:
    t = get_theme_tokens(theme)
    return f"""
    QMainWindow, QWidget {{
        background-color: {t["bg_canvas"]};
        color: {t["text_primary"]};
        font-family: "Cantarell", "Inter", "Noto Sans", sans-serif;
        font-size: 13px;
    }}

    QFrame#NavRail {{
        background-color: {t["bg_rail"]};
        border-right: 1px solid {t["border"]};
    }}

    QLabel#BrandTitle {{
        font-size: 18px;
        font-weight: 700;
        letter-spacing: 3px;
        color: {t["accent"]};
        background: transparent;
    }}

    QLabel#BrandSubtitle {{
        font-size: 11px;
        color: {t["text_muted"]};
        background: transparent;
    }}

    QLabel#SectionTitle {{
        font-size: 20px;
        font-weight: 700;
        color: {t["text_primary"]};
        background: transparent;
    }}

    QLabel#SectionSubtitle {{
        font-size: 12px;
        color: {t["text_secondary"]};
        background: transparent;
    }}

    QLabel#MutedLabel {{
        color: {t["text_secondary"]};
        font-size: 12px;
        background: transparent;
    }}

    QPushButton#NavButton {{
        text-align: left;
        padding: 10px 14px;
        border: 1px solid transparent;
        border-radius: 9px;
        background-color: transparent;
        color: {t["text_secondary"]};
        font-weight: 600;
    }}

    QPushButton#NavButton:hover {{
        background-color: {t["bg_elevated"]};
        color: {t["text_primary"]};
    }}

    QPushButton#NavButton[active="true"] {{
        background-color: {t["bg_elevated"]};
        border: 1px solid {t["accent"]};
        color: {t["accent"]};
    }}

    QFrame#Card {{
        background-color: {t["bg_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 12px;
    }}

    QFrame#SourceCard {{
        background-color: {t["bg_elevated"]};
        border: 1px solid {t["border"]};
        border-left: 3px solid {t["accent"]};
        border-radius: 8px;
    }}

    QFrame#ErrorBanner {{
        background-color: {t["danger_bg"]};
        border: 1px solid {t["danger"]};
        border-radius: 8px;
    }}

    QLabel#ErrorBannerText {{
        color: {t["danger"]};
        font-weight: 600;
        background: transparent;
    }}

    QFrame#BusyBar {{
        background-color: {t["bg_surface"]};
        border-bottom: 1px solid {t["border"]};
    }}

    QLabel#BusyLabel {{
        color: {t["text_secondary"]};
        font-size: 12px;
        font-weight: 600;
        background: transparent;
    }}

    QLabel#StatusPill {{
        padding: 4px 10px;
        border-radius: 10px;
        background-color: {t["bg_elevated"]};
        border: 1px solid {t["border"]};
        color: {t["text_secondary"]};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#StatusPill[status="ok"] {{
        color: {t["ok"]};
        border-color: {t["ok"]};
    }}

    QLabel#StatusPill[status="warn"] {{
        color: {t["warn"]};
        border-color: {t["warn"]};
    }}

    QLabel#StatusPill[status="error"] {{
        color: {t["danger"]};
        border-color: {t["danger"]};
    }}

    QPushButton {{
        background-color: {t["bg_elevated"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border"]};
        border-radius: 8px;
        padding: 7px 14px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        border-color: {t["accent"]};
    }}

    QPushButton:disabled {{
        color: {t["text_muted"]};
    }}

    QPushButton#PrimaryButton {{
        background-color: {t["accent"]};
        color: {t["accent_text"]};
        border: 1px solid {t["accent"]};
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: {t["accent_hover"]};
        border-color: {t["accent_hover"]};
    }}

    QPushButton#DangerButton {{
        background-color: {t["danger_bg"]};
        color: {t["danger"]};
        border: 1px solid {t["danger"]};
    }}

    QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox {{
        background-color: {t["bg_input"]};
        color: {t["text_primary"]};
        border: 1px solid {t["border"]};
        border-radius: 8px;
        padding: 6px 10px;
    }}

    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
        border-color: {t["border_focus"]};
    }}

    QListWidget, QTableWidget {{
        background-color: {t["bg_surface"]};
        border: 1px solid {t["border"]};
        border-radius: 10px;
        outline: none;
    }}

    QListWidget::item {{
        padding: 8px 10px;
        border-radius: 6px;
    }}

    QListWidget::item:selected {{
        background-color: {t["bg_elevated"]};
        color: {t["accent"]};
    }}

    QProgressBar {{
        border: 1px solid {t["border"]};
        border-radius: 5px;
        background-color: {t["bg_input"]};
        text-align: center;
        height: 8px;
    }}

    QProgressBar::chunk {{
        background-color: {t["accent"]};
        border-radius: 4px;
    }}
    """
