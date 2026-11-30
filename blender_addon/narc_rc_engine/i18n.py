import json
from pathlib import Path
import bpy

_CACHE = {}


def _load_locale_dict(lang_code: str) -> dict:
    if lang_code in _CACHE:
        return _CACHE[lang_code]
    here = Path(__file__).resolve().parent
    candidates = [
        here / "locales" / f"blender_{lang_code}.json",
        here.parent.parent / "locales" / f"blender_{lang_code}.json",
    ]
    for path in candidates:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                _CACHE[lang_code] = data
                return data
    _CACHE[lang_code] = {}
    return {}


def active_lang(scene=None) -> str:
    if scene is not None and hasattr(scene, "narc_rc"):
        pref = scene.narc_rc.ui_lang
        if pref == "FR":
            return "fr"
        if pref == "EN":
            return "en"
    loc = getattr(bpy.app.translations, "locale", "fr_FR") or "fr_FR"
    return "fr" if loc.lower().startswith("fr") else "en"


def tr(key: str, scene=None, **kwargs) -> str:
    lang = active_lang(scene)
    table = _load_locale_dict(lang)
    text = table.get(key)
    if text is None:
        text = _load_locale_dict("en").get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
