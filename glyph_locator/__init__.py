"""Zero-Shot CJK Glyph Locator: open-vocabulary Chinese character localization by glyph-template matching."""
__all__ = ["GlyphLocator"]
__version__ = "2.0.0"


def __getattr__(name):  # lazy, so `python -m glyph_locator.infer` does not import infer twice
    if name == "GlyphLocator":
        from .infer import GlyphLocator

        return GlyphLocator
    raise AttributeError(name)
